import torch

from nmt.data import BOS_ID
from nmt.decoding import beam_search, greedy_decode
from nmt.model import ModelConfig, Transformer, causal_mask


def tiny_model():
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=50, d_model=32, n_heads=4, n_enc_layers=2, n_dec_layers=2,
                      d_ff=64, dropout=0.0, max_len=64)
    return Transformer(cfg).eval()


def test_causal_mask_shape_and_values():
    m = causal_mask(4, torch.device("cpu"))
    assert m.shape == (4, 4)
    assert m[0, 1].item() is False and m[3, 0].item() is True


def test_future_tokens_do_not_affect_past_logits():
    model = tiny_model()
    src = torch.randint(4, 50, (2, 7))
    tgt = torch.randint(4, 50, (2, 6))
    tgt2 = tgt.clone()
    tgt2[:, 4:] = torch.randint(4, 50, (2, 2))
    a, b = model(src, tgt), model(src, tgt2)
    assert torch.allclose(a[:, :4], b[:, :4], atol=1e-5)


def test_padding_in_source_is_ignored():
    model = tiny_model()
    src = torch.randint(4, 50, (1, 5))
    padded = torch.cat([src, torch.zeros(1, 3, dtype=torch.long)], dim=1)
    tgt = torch.randint(4, 50, (1, 4))
    assert torch.allclose(model(src, tgt), model(padded, tgt), atol=1e-5)


def test_incremental_decoding_matches_full_forward():
    model = tiny_model()
    src = torch.randint(4, 50, (3, 6))
    tgt = torch.cat([torch.full((3, 1), BOS_ID), torch.randint(4, 50, (3, 5))], dim=1)
    full = model(src, tgt)
    memory, src_mask = model.encode(src)
    cache = model.new_cache()
    for t in range(tgt.size(1)):
        step = model.decode_step(tgt[:, t : t + 1], memory, src_mask, cache, t)
        assert torch.allclose(step, full[:, t], atol=1e-4)


def test_beam_one_equals_greedy_and_beam_runs():
    model = tiny_model()
    src = torch.randint(4, 50, (3, 6))
    assert beam_search(model, src, beam_size=1) == greedy_decode(model, src)
    out = beam_search(model, src, beam_size=4)
    assert len(out) == 3 and all(isinstance(t, int) for seq in out for t in seq)
