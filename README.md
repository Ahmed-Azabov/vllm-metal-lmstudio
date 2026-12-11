# vllm-metal-lmstudio

Run Homebrew **[vLLM-Metal](https://github.com/vllm-project/vllm-metal)** (`0.34.0`) directly inside **LM Studio** on Apple Silicon via LM Studio's `omlx-server` backend protocol—without modifying LM Studio, model weights, or Homebrew packages.

## Features

- **Drop-in LM Studio integration:** Translates LM Studio `omlx-server` CLI flags, `model_settings.json`, `settings.json`, bearer authentication, `/health`, `/v1/models/status`, `/v1/tokenize`, and `/v1/detokenize` to vLLM-Metal.
- **Zero weight duplication:** Resolves LM Studio model symlinks to canonical local safetensors/MLX directories and enforces offline loading (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`).
- **Fast cold-start optimizations:** Skips unnecessary `torchvision` imports for text-only LLMs (`sitecustomize.py`) and disables FastAPI Swagger/ReDoc docs and Uvicorn access logs by default.
- **Model-aware parser auto-detection:** Automatically configures `--reasoning-parser` and `--tool-call-parser` for LFM2.5 (`deepseek_r1` + `lfm2`), Qwen3 / Qwen3-Coder (`qwen3` + `hermes`/`qwen3_coder`), and GPT-OSS (`openai_gptoss` + `openai`).
- **Clean uninstall:** `./uninstall.sh` removes the extension cleanly without touching LM Studio or Homebrew.

## Quick Start (3 Steps)

### 1. Prerequisites
- **Apple Silicon Mac** (macOS 15+) with **LM Studio** installed.
- Install the **oMLX** runtime once inside LM Studio's **Runtime Manager** (this provides `liblmstudio_bindings.node`).
- Install `vllm-metal` via Homebrew:
  ```bash
  brew install vllm-metal
  ```

### 2. Install the Adapter
```bash
git clone https://github.com/<your-username>/vllm-metal-lmstudio.git
cd vllm-metal-lmstudio
./install.sh
```
`install.sh` automatically detects your Homebrew `vllm-metal` Python and your LM Studio `omlx` bindings, then installs the extension to `~/.lmstudio/extensions/backends/vllm-metal-mac-arm64-apple-metal-advsimd-0.34.0`.

### 3. Activate in LM Studio
Restart LM Studio (or run `lms daemon down && lms daemon up`), select **vLLM-Metal** as your runtime in LM Studio, and load your MLX/safetensors model.

---

## Tested Hardware & Model Benchmarks

Verified on **Apple M4 Pro (24 GB unified memory)** serving **`LiquidAI/LFM2.5-24B-A2B-MLX-4bit`** (`12.65 GiB`, `Lfm2MoeForCausalLM`) with `vllm-metal 0.34.0`:

| Metric | Clean `8192` Baseline | Optimized `32768` (`ctx32k_verify`) |
| --- | --- | --- |
| **Cold Load & Admission** | 22.77 s | **17.11 s** (`16.70 s` startup) |
| **Sequential (`concurrency=1`)** | 64.49 tok/s | **87.99 tok/s** *(89.50 tok/s live stream)* |
| **Parallel-2 (`concurrency=2`)** | 98.76 tok/s | **133.27 tok/s** |
| **Parallel-4 (`concurrency=4`)** | 121.96 tok/s | **180.43 tok/s** |
| **TTFT** | 123 ms | **132 ms** |
| **Phase C Checks** | Pass | **Pass** (`json_schema`, `reasoning_effort`, tool calling) |

Reproducible benchmark reports are included in `benchmark_results/`:
- `benchmark_results/03_baseline_clean.json`
- `benchmark_results/p0_verify.json`
- `benchmark_results/ctx32k_verify.json`

## Running Tests & Benchmarks

Run the full adapter test suite using Homebrew's `vllm-metal` Python:
```bash
/opt/homebrew/opt/vllm-metal/libexec/bin/python3 -m unittest tests/test_adapter.py
```

Run the live LM Studio end-to-end benchmark at `32768` context:
```bash
PYTHONUNBUFFERED=1 /opt/homebrew/opt/vllm-metal/libexec/bin/python3 \
  scripts/benchmark_live.py \
  --mode lms \
  --profile original \
  --context-length 32768 \
  --name "ctx32k_verify"
```

## Optional Environment Variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `VLLM_METAL_PYTHON` | Auto-detected | Override path to `vllm-metal` Python executable |
| `VLLM_LMSTUDIO_SKIP_TORCHVISION` | `1` | Skip `torchvision` import for text-only models |
| `VLLM_LMSTUDIO_DISABLE_FASTAPI_DOCS` | `1` | Disable `/docs` and `/redoc` for faster startup |
| `VLLM_LMSTUDIO_DISABLE_ACCESS_LOG` | `1` | Disable per-request Uvicorn access logs |
| `VLLM_LMSTUDIO_TURBOQUANT` | `0` | Opt-in quantized KV cache (`k_quant=q4_0` default) |
| `VLLM_LMSTUDIO_REASONING_PARSER` | Auto | Override reasoning parser (`none` to disable) |
| `VLLM_LMSTUDIO_TOOL_CALL_PARSER` | Auto | Override tool-call parser (`none` to disable) |

## FAQ & Troubleshooting

- **Why does LM Studio's UI show ~750 MB of RAM instead of ~15 GB?**
  `vllm-metal` runs two processes: the `APIServer` parent process (~756 MB, which LM Studio monitors for its UI bar) and the `VLLM::EngineCore` child worker (~15 GB, which holds the weights and Metal KV cache). The full model is resident in unified memory.
- **Context length limits on 24 GB Macs:**
  Without KV quantization, `LFM2.5-24B-A2B-MLX-4bit` (`12.65 GiB` weights) leaves roughly `0.76–0.97 GiB` for KV cache, which supports up to **32,768** context cleanly with native Metal attention.
- **Uninstalling:**
  Run `./uninstall.sh` and restart LM Studio.

## License

[MIT](LICENSE)
