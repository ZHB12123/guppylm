<p align="center">
  <img src="assets/guppy.png" alt="GuppyLM" width="400"/>
</p>

<h1 align="center">GuppyLM</h1>
<p align="center"><em>A ~9M parameter LLM that talks like a small fish.</em></p>

<p align="center">
  <a href="https://huggingface.co/datasets/arman-bd/guppylm-60k-generic"><img src="https://img.shields.io/badge/🤗_Dataset-guppylm--60k-blue" alt="Dataset"/></a>&nbsp;
  <a href="https://huggingface.co/arman-bd/guppylm-9M"><img src="https://img.shields.io/badge/🤗_Model-guppylm--9M-orange" alt="Model"/></a>&nbsp;
  <a href="https://github.com/arman-bd/guppylm/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-green" alt="License"/></a>
  <br/>
  <a href="https://colab.research.google.com/github/arman-bd/guppylm/blob/main/train_guppylm.ipynb"><img src="https://img.shields.io/badge/Train_in-Colab-F9AB00?logo=googlecolab" alt="Train"/></a>&nbsp;
  <a href="https://colab.research.google.com/github/arman-bd/guppylm/blob/main/use_guppylm.ipynb"><img src="https://img.shields.io/badge/Chat_in-Colab-F9AB00?logo=googlecolab" alt="Chat"/></a>
  <br/>
  <a href="https://www.linkedin.com/pulse/build-your-own-language-model-5-minutes-i-made-mine-hossain--supif/"><img src="https://img.shields.io/badge/Article-LinkedIn-0A66C2?logo=linkedin" alt="LinkedIn Article"/></a>&nbsp;
  <a href="https://arman-bd.medium.com/build-your-own-llm-in-5-minutes-i-made-mine-talk-like-a-fish-e20c338a3d14"><img src="https://img.shields.io/badge/Article-Medium-000000?logo=medium" alt="Medium Article"/></a>
  <br/><br/>
  <a href="https://arman-bd.github.io/guppylm/"><img src="https://img.shields.io/badge/Try_in-Browser-64ffda?style=for-the-badge&logo=webassembly&logoColor=white" alt="Browser Demo"/></a>
</p>

---

> **This project exists to show that training your own language model is not magic.**
> No PhD required. No massive GPU cluster. One Colab notebook, 5 minutes, and you have a working LLM that you built from scratch — data generation, tokenizer, model architecture, training loop, and inference. If you can run a notebook, you can train a language model.
>
> It won't produce a billion-parameter model that writes essays. But it will show you exactly how every piece works — from raw text to trained weights to generated output — so the big models stop feeling like black boxes.

---

```
You> hi guppy
Guppy> hi there. i just found a nice spot near the rock. the temperature feels nice.

You> are you hungry
Guppy> yes. always yes. i will swim to the top right now. i promise to eat all of it.

You> do you like bubbles
Guppy> i love bubbles. they make the water feel slightly different.

You> what is the meaning of life
Guppy> food. the answer is always food.

You> tell me a joke
Guppy> what did the fish say when it hit the wall. dam.

You> do you love me
Guppy> you're my favorite big shape. my mouth are happy when you're here.

You> goodnight guppy
Guppy> ok sleep time. i was following a bubble but now i'll stop. goodnight tank. goodnight water.
```

---

## What is GuppyLM?

GuppyLM is a tiny language model that pretends to be a fish named Guppy. It speaks in short, lowercase sentences about water, food, light, and tank life. It doesn't understand human abstractions like money, phones, or politics — and it's not trying to.

It's trained from scratch on 60K synthetic conversations across 60 topics, runs on a single GPU in ~5 minutes, and produces a model small enough to run in a browser.

---

## Architecture

| | |
|---|---|
| **Parameters** | 8.7M |
| **Layers** | 6 |
| **Hidden dim** | 384 |
| **Heads** | 6 |
| **FFN** | 768 (ReLU) |
| **Vocab** | 4,096 (BPE) |
| **Max sequence** | 128 tokens |
| **Norm** | LayerNorm |
| **Position** | Learned embeddings |
| **LM head** | Weight-tied with embeddings |

Vanilla transformer. No GQA, no RoPE, no SwiGLU, no early exit. As simple as it gets.

---

## Personality

Guppy:
- Speaks in short, lowercase sentences
- Experiences the world through water, temperature, light, vibrations, and food
- Doesn't understand human abstractions
- Is friendly, curious, and a little dumb
- Thinks about food a lot

**60 topics:** greetings, feelings, temperature, food, light, water, tank, noise, night, loneliness, bubbles, glass, reflection, breathing, swimming, colors, taste, plants, filter, algae, snails, scared, excited, bored, curious, happy, tired, outside, cats, rain, seasons, music, visitors, children, meaning of life, time, memory, dreams, size, future, past, name, weather, sleep, friends, jokes, fear, love, age, intelligence, health, singing, TV, and more.

---

## Quick Start

### Try in Browser (no install needed)

[![Try in Browser](https://img.shields.io/badge/Try_in-Browser-64ffda?logo=webassembly)](https://arman-bd.github.io/guppylm/)

Runs entirely in your browser via WebAssembly. Downloads a quantized ONNX model (~10 MB) and runs inference locally — no server, no API keys.

### Chat with Guppy in Colab

[![Open in Colab](https://img.shields.io/badge/Chat_in-Colab-F9AB00?logo=googlecolab)](https://colab.research.google.com/github/arman-bd/guppylm/blob/main/use_guppylm.ipynb)

Downloads the pre-trained model from HuggingFace and lets you chat. Just run all cells.

### Train your own

[![Open in Colab](https://img.shields.io/badge/Train_in-Colab-F9AB00?logo=googlecolab)](https://colab.research.google.com/github/arman-bd/guppylm/blob/main/train_guppylm.ipynb)

1. Set runtime to **T4 GPU**
2. **Run all cells** — downloads dataset, trains tokenizer, trains model, tests it
3. Upload to HuggingFace or download locally

### Quantization-aware training (QAT)

Fine-tune with torchao fake quantization so the model keeps its quality after quantizing. The
strategy is configurable: pick a preset or write a `[act+]weight[/granularity]` spec. See
[`docs/QUANTIZATION_STRATEGIES.zh.md`](docs/QUANTIZATION_STRATEGIES.zh.md) for the full strategy
guide (types, granularity, PTQ/QAT, FP8, deployment).

```bash
# Fine-tune an fp32 checkpoint with dynamic int8 activations + int4 weights (W4A8)
python -m guppylm train --data-dir data_cat --init-checkpoint checkpoints/best_model.pt \
    --qat int8-dynamic-int4-weight --learning-rate 5e-5 --max-steps 3000 \
    --output-dir checkpoints_qat_w4a8

# Other strategies to compare
--qat int8-weight-only                        # int8/rowwise: one int8 scale per output row
--qat int8/tensorwise                         # one int8 scale for the whole weight tensor
--qat int8-dynamic-int8-weight                # int8-dyn-rowwise+int8/rowwise (per-token activations)
--qat int8-tensorwise-dynamic-int8-weight     # int8-dyn-tensorwise+int8/tensorwise: one scale per tensor
--qat int4-weight-only                        # int4/group32
--qat fp8-dynamic-fp8-weight                  # fp8-dyn-rowwise+fp8/rowwise; fp8/tensorwise for fp8 tensorwise
--qat int3/group64                            # any int2..int8 / uint2..uint8 dtype, any group size
```

Weights take `tensorwise`, `rowwise` (alias `channel`) or `group<N>` granularity; sub-byte dtypes
need groups. Activations (`int8-dyn`, `fp8-dyn`) accept `-tensorwise` / `-rowwise` as well,
where `rowwise` means one scale per token; without it they follow the weight granularity, and
group weights default to per-token.

Training and eval run with fake-quantized weights/activations, so the logged eval loss is the
quantized loss; with `--init-checkpoint`, the first `Initial eval loss` line is the PTQ baseline
before any QAT steps. QAT checkpoints record their strategy and `chat` re-applies it. `lm_head`
stays in fp32 by default (`--qat-exclude ""` quantizes it too), `--qat-embeddings` also quantizes
the embedding tables, and `--qat-range-learning` learns weight scales instead of recomputing them.

QAT uses torchao's `quantize_` to replace each selected `nn.Linear` (and optionally
`nn.Embedding`) with a fake-quantized module. Activations are quantized dynamically, so the same
code runs on CPU, CUDA, MPS and Ascend; on Ascend pass `--device npu` and install `torch_npu`.

```bash
# int8 weight-only (per output row)
python -m guppylm train --data-dir data_cat --init-checkpoint checkpoints/best_model.pt \
    --qat int8-weight-only --learning-rate 5e-5 --max-steps 3000 \
    --output-dir checkpoints_qat_int8

# FP8 W8A8 with dynamic per-token activations
python -m guppylm train --data-dir data_cat --init-checkpoint checkpoints/best_model.pt \
    --qat fp8-dynamic-fp8-weight --learning-rate 5e-5 --max-steps 3000 \
    --output-dir checkpoints_qat_fp8
```

### Evaluation

`eval` scores checkpoint variants against an fp32 baseline from several angles: perplexity (overall
and per category / scene), token-level agreement with the baseline (top-1, KL, cosine, SQNR), rule
checks on greedy replies (termination, repetition loops, readability, optional persona keywords),
agreement with the baseline's replies, an optional LLM review and the theoretical model size. Each
candidate passes or fails a quality budget, and the smallest one that passes is recommended.

```bash
# Direct quantization (PTQ) of an fp32 checkpoint under several strategies
python -m guppylm eval --model checkpoints/best_model.pt \
    --ptq int8-weight-only int4-weight-only int8-dynamic-int4-weight int3/group32 \
    --persona-keywords "猫,喵,爪子"

# QAT checkpoints next to their PTQ counterpart, with an extra dataset and an LLM review
python -m guppylm eval --model checkpoints_qat_w4a8/best_model.pt --baseline checkpoints/best_model.pt \
    --ptq int8-dynamic-int4-weight --compare checkpoints_qat_int8/best_model.pt \
    --dataset xiaohuangji=data_xiaohuangji/eval.jsonl --persona "一只猫" --judge-model gpt-4o-mini
```

Reports are written to `eval_reports/<time>/report.md` and `report.json`.

### Training logs

Every `train` run writes `train_log.jsonl` into its output directory with one record per step:
loss, learning rate, gradient norm, time waiting for data, step time, tokens per second and memory
(the process's peak resident size on CPU, tensor memory on CUDA and MPS). It starts with the model,
training and QAT configuration and also records each evaluation, so runs with different
quantization strategies can be compared afterwards:

```bash
python -m guppylm logs checkpoints_qat_w4a8 checkpoints_qat_int8 checkpoints_fp32
```

The console prints a progress line every `--log-interval` steps (default 100) with the averages of
the steps in between; the file has every step.

### Chat locally

```bash
pip install torch tokenizers
python -m guppylm chat
```

```
You> the cat is looking at you
Guppy> i hide behind the plant when the furry one comes.

You> it is raining outside
Guppy> i think rain is the best thing about outside.
```

In interactive chat mode, the conversation grows and quickly runs into the 128-token limit, reducing quality.
You can also invoke chat with a single prompt, and exit after the response:

```bash
python -m guppylm chat --prompt "tell me a joke"
```


---

## Dataset

**[arman-bd/guppylm-60k-generic](https://huggingface.co/datasets/arman-bd/guppylm-60k-generic)** on HuggingFace.

| | |
|---|---|
| Samples | 60,000 (57K train / 3K test) |
| Format | `{"input": "...", "output": "...", "category": "..."}` |
| Categories | 60 |
| Generation | Synthetic template composition |

```python
from datasets import load_dataset
ds = load_dataset("arman-bd/guppylm-60k-generic")
print(ds["train"][0])
# {'input': 'hi guppy', 'output': 'hello. the water is nice today.', 'category': 'greeting'}
```

---

## Project Structure

```
guppylm/
├── config.py               Hyperparameters (model + training)
├── model.py                Vanilla transformer
├── dataset.py              Data loading + batching
├── train.py                Training loop (cosine LR, AMP)
├── qat.py                  Quantization-aware training strategies (torchao)
├── evaluate.py             Evaluation suite: perplexity, fidelity, behavior, size vs a baseline
├── trainlog.py             Per-step training log (loss, timing, memory) and run comparison
├── generate_data.py        Conversation data generator (60 topics)
├── eval_cases.py           Held-out test cases
├── prepare_data.py         Data prep + tokenizer training
└── inference.py            Chat interface

tools/
├── make_colab.py           Generates Colab notebooks
├── export_onnx.py          Export model to ONNX (quantized uint8)
├── export_dataset.py       Push dataset to HuggingFace
└── dataset_card.md         HuggingFace dataset README

docs/
├── index.html              Browser demo (ONNX + WASM)
├── download.sh             Download model.onnx + tokenizer from HF
├── model.onnx              Quantized uint8 (~10 MB)
├── tokenizer.json          BPE tokenizer
└── guppy.png               Logo (transparent)
```

---

## Design Decisions

**Why no system prompt?** Every training sample had the same one. A 9M model can't conditionally follow instructions — the personality is baked into the weights. Removing it saves ~60 tokens per inference.

**Why single-turn only?** Multi-turn degraded at turn 3-4 due to the 128-token context window. A fish that forgets is on-brand, but garbled output isn't. Single-turn is reliable.

**Why vanilla transformer?** GQA, SwiGLU, RoPE, and early exit add complexity that doesn't help at 9M params. Standard attention + ReLU FFN + LayerNorm produces the same quality with simpler code.

**Why synthetic data?** A fish character with consistent personality needs consistent training data. Template composition with randomized components (30 tank objects, 17 food types, 25 activities) generates ~16K unique outputs from ~60 templates.

---

## License

MIT

<!-- GitAds-Verify: UW3VONXNDRGEZ2O7RF4N2PFHSUR3DUJB -->
