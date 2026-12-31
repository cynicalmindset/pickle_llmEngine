# pickle_llmEngine

A minimal LLM inference engine built from scratch in **NumPy** for Qwen3 models. All transformer operations (linear layers, RMSNorm, QK-norm, RoPE, causal grouped-query attention, SwiGLU MLP, KV cache, and sampling) are implemented directly in NumPy on CPU.

## Benchmarks & Metrics

Measured locally on CPU (`models/qwen3`, FP32 runtime) on `HP Pavilion Laptop 15-eg2xxx`.

### KV Cache Comparison (`python bench.py`)

Prompt: `"The capital of France is"` (`MAX_NEW = 8`)

| Mode | Prefill | Decode | Decode Speed | Output Match |
| --- | ---: | ---: | ---: | :---: |
| Without KV cache | 1.108 s | 3.18 s | 2.20 steps/s | — |
| With KV cache | 0.322 s | 1.501 s | 4.66 steps/s | Identical |
| **Speedup** | **3.44×** | **2.12×** | **2.12×** | — |

Generated output (both modes):
```text
Paris. The capital of Italy is Rome
```

### Interactive Run (`python main.py`)

```text
Your prompt: tell me india capital
Prefill: 0.817 seconds
Decode: 1.424 seconds
Decode steps/s: 6.32
Answer: India's capital is **New Delhi**.
```

## Model Details (`models/qwen3`)

Loaded from local Hugging Face checkpoint files (`config.json`):

| Setting | Value |
| --- | --- |
| Architecture | `Qwen3ForCausalLM` |
| Layers | 28 |
| Hidden size | 1024 |
| Intermediate size (MLP) | 3072 |
| Attention heads / KV heads | 16 / 8 (GQA, 2:1) |
| Head dim | 128 |
| Activation | `silu` |
| RMSNorm eps | `1e-06` |
| RoPE theta | `1000000` |
| Vocab size | 151936 |
| Max context length | 40960 |
| Tied word embeddings | `true` |
| Stored weight dtype | `bfloat16` (converted to `float32` at load time) |

## Implementation Notes

- **BF16 → FP32 conversion:** Weights are loaded with `safetensors` + PyTorch (`framework="pt"`) and converted from BF16 to FP32 NumPy arrays because all math runs in NumPy.
- **No manual `mmap`:** `safetensors.safe_open` already handles efficient file reading and memory-mapped access under the hood.
- **Inference features:**
  - `loader.py` — loads `config.json` and `model.safetensors` into FP32 NumPy arrays.
  - `math_op.py` — `linear`, `rms_norm`, numerically stable `silu` and `softmax`, `rope_tables`, `apply_rope`, and causal GQA `attention`.
  - `model.py` — preallocated KV cache (`create_cache`), `transformer_block` (with QK normalization and SwiGLU MLP), and `forward` pass.
  - `generate.py` — chunked prefill, optional KV cache decoding, greedy / temperature / `top_k` / `top_p` sampling, and stop-token handling.

## Project Structure

```text
pickle_engine/
├── loader.py                  # Checkpoint & config loader
├── math_op.py                 # Core NumPy ops (linear, rms_norm, silu, softmax, RoPE, attention)
├── model.py                   # KV cache, transformer block, and forward pass
├── generate.py                # Token sampling and generation loop
├── main.py                    # Interactive CLI chat entrypoint
├── bench.py                   # With vs without KV cache benchmark
├── requirements.txt
└── tests/
    ├── test_engine.py         # Unit tests for math ops and sampling
    ├── test_reference_tiny.py # Numerical parity vs tiny random HF Qwen3 model
    ├── test_reference_full.py # Full parity check vs local Qwen3 model
    ├── test_linear.py
    ├── test_norm.py
    ├── test_attention.py
    ├── test_cache.py
    └── test_forward.py
```

### Expected Model Folder (`models/qwen3/`, git-ignored)

| File | Description |
| --- | --- |
| `config.json` | Architecture settings |
| `model.safetensors` | Learned weights (~1.5 GB) |
| `tokenizer.json` | Text-to-token mapping |
| `tokenizer_config.json` | Tokenizer and chat settings |
| `generation_config.json` | Suggested generation settings |

## Setup & Usage

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

> Note: `loader.py` and the Hugging Face reference tests also require `torch` installed in the environment.

Run interactive generation:

```bash
python main.py
```

Run the KV cache benchmark:

```bash
python bench.py
```

Run tests from the repo root as modules:

```bash
python -m tests.test_engine
python -m tests.test_reference_tiny
python -m tests.test_reference_full
```
