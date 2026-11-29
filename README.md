# Transformer-Based Neural Machine Translation Engine

[Try the live English-to-German demo](https://63shivendra.github.io/Transformer-Based-Neural-Machine-Translation-Engine/)

Translate short English sentences with an encoder–decoder Transformer implemented from scratch in PyTorch. The public demo runs the trained model in the browser with ONNX Runtime Web. Enter your own sentence or choose an example, then compare greedy decoding and beam search.

## What the project implements

- Multi-head attention, sinusoidal positional encoding, causal and padding masks, and tied input and output embeddings.
- A joint English–German BPE tokenizer, token-budgeted training batches, Adam with warmup, label smoothing, and checkpoint averaging.
- Greedy decoding and batched beam search with a key/value cache. The browser uses the same model weights and exports the cached decoder step to ONNX.
- A FastAPI service with `/api/translate`, `/api/info`, `/health`, and interactive API docs at `/docs`.

## Model and evaluation

The demo was trained on the English–German captions in Multi30k. It works best on short, concrete descriptions of everyday scenes. [Multi30k project](https://github.com/multi30k/dataset) · [Dataset snapshot](https://huggingface.co/datasets/bentrevett/multi30k/tree/4589883f3d09d4ef6361784e03f0ead219836469)

The 1.8M-parameter model scored **35.07 BLEU** and **59.04 chrF** on all 1,000 Multi30k `test2016` captions with beam size 4. Batched decoding reached **4,119.2 generated tokens/s**, and P95 latency was **32.3 ms** over 100 warmed single-sentence requests on a four-thread GitHub runner CPU. The public page also measures each browser request on the visitor's device. The release contains the weights, tokenizer, training log, and `results/metrics.json`. [Model release](https://github.com/63shivendra/Transformer-Based-Neural-Machine-Translation-Engine/releases/tag/multi30k-demo-v1)

## Run the FastAPI demo locally

Download `multi30k-demo.zip` from the model release into the repository folder and run these commands. Python 3.12 matches the hosted builds.

```sh
python -m zipfile -e multi30k-demo.zip .
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-serve.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 7860
```

Open `http://127.0.0.1:7860`. You can also use the Dockerfile to build the CPU service from the same extracted artifacts. [Dockerfile](Dockerfile)

## Reproduce the demo

The training workflow records the exact training and benchmark commands and publishes the resulting files as a run artifact. The Pages workflow builds from the versioned model release and compares the ONNX decoder and browser outputs against PyTorch before publishing. [Training workflow](.github/workflows/train-demo.yml) · [Pages workflow](.github/workflows/deploy-pages.yml)
