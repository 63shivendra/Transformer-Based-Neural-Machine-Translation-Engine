"""Export the trained encoder and cached decoder step for ONNX Runtime Web."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch import nn

from .data import BOS_ID, EOS_ID, PAD_ID
from .translator import Translator


class Encoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, source):
        memory, mask = self.model.encode(source)
        projections = []
        for layer in self.model.decoder:
            attention = layer.cross_attn
            projections.extend((attention._split_heads(attention.k_proj(memory)),
                                attention._split_heads(attention.v_proj(memory))))
        return (mask, *projections)


class DecoderStep(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, token, position, parent, mask, *projections):
        cache = self.model.new_cache()
        self_state_size = 2 * len(cache)
        for i, layer in enumerate(cache):
            key, value = projections[2 * i : 2 * i + 2]
            layer["self"].update(k=key.index_select(0, parent), v=value.index_select(0, parent))
            key, value = projections[self_state_size + 2 * i : self_state_size + 2 * i + 2]
            layer["cross"].update(k=key, v=value)

        # All cross-attention projections are cached, so the decoder can omit encoder memory.
        logits = self.model.decode_step(token, None, mask, cache, position)
        return (logits, *(layer["self"][name] for layer in cache for name in ("k", "v")))


@torch.no_grad()
def export(translator: Translator, out: Path):
    model = translator.model
    config = model.cfg
    out.mkdir(parents=True, exist_ok=True)
    indices = range(2 * len(model.decoder))
    cross_names = [f"cross_{i}" for i in indices]
    past_names = [f"past_{i}" for i in indices]
    present_names = [f"present_{i}" for i in indices]
    head_size = config.d_model // config.n_heads

    encoder = Encoder(model).eval()
    source = torch.tensor([[4, 5, 6, 7, 8, 9]], dtype=torch.long)
    mask, *cross = encoder(source)
    cross_axes = {name: {2: "source_length"} for name in cross_names}
    torch.onnx.export(
        encoder, (source,), out / "encoder.onnx", opset_version=17, dynamo=False,
        input_names=["source"], output_names=["mask", *cross_names],
        dynamic_axes={"source": {1: "source_length"}, "mask": {3: "source_length"}, **cross_axes},
    )

    decoder = DecoderStep(model).eval()
    token = torch.full((2, 1), BOS_ID, dtype=torch.long)
    position = torch.tensor(2, dtype=torch.long)
    parent = torch.tensor([1, 0], dtype=torch.long)
    past = [torch.zeros(2, config.n_heads, 2, head_size) for _ in past_names]
    torch.onnx.export(
        decoder, (token, position, parent, mask, *past, *cross), out / "decoder_step.onnx",
        opset_version=17, dynamo=False,
        input_names=["token", "position", "parent", "mask", *past_names, *cross_names],
        output_names=["logits", *present_names],
        dynamic_axes={
            "token": {0: "beams"}, "parent": {0: "beams"}, "logits": {0: "beams"},
            "mask": {3: "source_length"}, **cross_axes,
            **{name: {0: "previous_beams", 2: "past_length"} for name in past_names},
            **{name: {0: "beams", 2: "present_length"} for name in present_names},
        },
    )

    # Exercise zero-length initial caches, changing beam width and reordered parents.
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    enc_session = ort.InferenceSession(out / "encoder.onnx", options, providers=["CPUExecutionProvider"])
    dec_session = ort.InferenceSession(out / "decoder_step.onnx", options, providers=["CPUExecutionProvider"])
    source = torch.tensor([[7, 8, 9, 10, PAD_ID]])
    memory, source_mask = model.encode(source)
    mask, *cross = enc_session.run(None, {"source": source.numpy()})
    past = [np.empty((1, config.n_heads, 0, head_size), dtype=np.float32) for _ in past_names]
    cache = model.new_cache()
    for step, (tokens, parents) in enumerate((([BOS_ID], [0]), ([4, 5, 6], [0, 0, 0]), ([7, 8, 9], [2, 0, 1]))):
        token = torch.tensor(tokens).view(-1, 1)
        parent = torch.tensor(parents)
        logits, *past = dec_session.run(None, {
            "token": token.numpy(), "position": np.array(step, dtype=np.int64),
            "parent": parent.numpy(), "mask": mask,
            **dict(zip(past_names, past)), **dict(zip(cross_names, cross)),
        })
        model.reorder_cache(cache, parent)
        expected = model.decode_step(token, memory, source_mask, cache, step)
        np.testing.assert_allclose(logits, expected.numpy(), atol=2e-4, rtol=2e-4)

    manifest = {
        "max_src_len": translator.max_src_len, "max_len": config.max_len,
        "n_heads": config.n_heads, "head_size": head_size, "vocab_size": config.vocab_size,
        "decoder_layers": len(model.decoder), "bos_id": BOS_ID, "eos_id": EOS_ID, "pad_id": PAD_ID,
    }
    (out / "model.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    smoke_sentences = [
        "A man is riding a bicycle down the street.",
        "Two children are playing in the snow.",
        "A woman is holding a cup of coffee.",
    ]
    smoke = [
        {"text": smoke_sentences[0], "beam": 4, "expected": translator.translate(smoke_sentences[:1], 4)[0]},
        {"text": "\n".join(smoke_sentences[1:]), "beam": 1,
         "expected": "\n".join(translator.translate(smoke_sentences[1:], 1))},
    ]
    (out / "smoke.json").write_text(json.dumps(smoke, ensure_ascii=False), encoding="utf-8")
    print(f"Exported {out} and verified cached decoder logits against PyTorch.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--out", type=Path, default=Path(".cache/web-model"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    export(Translator(args.artifacts_dir, device="cpu"), args.out)


if __name__ == "__main__":
    main()
