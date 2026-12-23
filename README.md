# v100-ash

100% pure-Rust LLM and encoder inference engine with `#![no_std]` `nvptx64-nvidia-cuda` GPU kernels targeting **NVIDIA Volta SM70 (Tesla V100)** Tensor Cores (`HMMA.884`).

~28.5k lines of Rust across 7 workspace crates — zero C/C++ or CUDA C++ source files.

## Workspace Crates

| Crate | Role |
|---|---|
| `catrt-cuda` | Minimal raw `libcuda.so.1` driver bindings (contexts, streams, events, CUDA graphs, pinned/UVA memory, module launch) |
| `catrt-kernels` | `#![no_std]` `nvptx64-nvidia-cuda` GPU kernels compiled with `rustc +nightly` + `ptxas -arch=sm_70 -O3` |
| `catrt-loader` | Memory-mapped safetensors loader with BF16→FP16 conversion and NVFP4 packed weight loading |
| `catrt-model` | TP=2 engine (`Tp2Engine`), DFlash2 draft/verify state, prefix cache, sampler, and `bench_qwen4` |
| `catrt-server` | OpenAI-compatible Axum HTTP/SSE server for Qwen4-35B-A3B NVFP4 TP=2 + DFlash2 (`N=1..8`) |
| `catrt-decide` | Single-pass `/v1/systemone` slot classifier server for `hs-decide-1-flash` (Qwen3.5-0.8B FP16) |
| `catrt-modernbert` | OpenAI-compatible embedding (`hs-embed-1`) and reranking (`hs-rerank-1`) server for ModernBERT FP16 |

## SM70 Kernel Highlights

- **Tensor Core FP16 GEMM & Flash Attention** (`mma.sync.aligned.m8n8k4` / `HMMA.884`) across decode, prefill, and encoder paths
- **NVFP4 MoE Emulation** with QPN2 decode kernels (register `x`-reuse / packed tiles) and `BM=32/64` HMMA prefill kernels
- **Hyper-Connections (HC)** pipelined 1-wave packed down/SiLU/inject and up/mix kernels
- **Gated DeltaNet (GDN)** WY-representation chunked prefill and register-resident delta-rule decode
- **QSA FP8 Attention** causal and sparse page-4 HMMA flash attention with lossless dense fast path
- **PLE UVA** zero-copy host n-gram table gather directly from pinned host memory over PCIe/NVLink
- **DFlash2 Speculative Decoding** TP=2 sharded draft/verify with warp-only Top-16 extraction
- **Qwen3.5-0.8B Decide** causal gated HMMA.884 flash attention
- **ModernBERT** variable-length HMMA.884 flash attention for batched embedding and reranking

## Benchmarks (2× Tesla V100-SXM3-32GB, SM70)

All measurements are lossless (bit-exact determinism or FP16 reference parity).

### `catrt-server` — Qwen4-35B-A3B NVFP4 TP=2 + PLE UVA + DFlash2 (`--spec-k 5`)

| Metric | Result |
|---|---|
| `N=1` TTFT | `9.3 ms` |
| Warm TTFT (`4096+64`) | `37.9 ms` |
| `N=1` decode | `239.5–263.2 tok/s` |
| `N=2` aggregate decode | `353.8 tok/s` |
| `N=8` aggregate decode | `735.9–787.6 tok/s` |
| Determinism | 32/32 bit-exact |

### `catrt-decide` — `hs-decide-1-flash` (Qwen3.5-0.8B FP16, GPU 0)

| Workload | Latency |
|---|---|
| 12 questions / 2.7k tokens | `191 ms` |
| 3 questions / 8k tokens | `701 ms` |
| Max numerical diff | `<= 0.00036` |

### `catrt-modernbert` — `hs-embed-1` & `hs-rerank-1` (ModernBERT FP16, GPU 1)

| Workload | Result |
|---|---|
| Embed (`b=1`) | `~3 ms` (`cosine >= 0.9999999`) |
| Rerank (`b=8`, 512 tokens) | `19.9 ms` (exact rank match) |

## Requirements

- Linux `x86_64`
- NVIDIA Volta (`sm_70`) GPU(s) (2× V100 recommended for TP=2 `catrt-server`)
- CUDA Toolkit 12.x (`ptxas` and `libcuda.so.1`)
- Rust nightly toolchain with `rust-src` and the `nvptx64-nvidia-cuda` target:
  ```bash
  rustup toolchain install nightly --component rust-src
  rustup target add nvptx64-nvidia-cuda --toolchain nightly
  ```

## Build

1. Build the pure-Rust SM70 GPU cubin (`bin/catrt_kernels_sm70.cubin`):
   ```bash
   ./build_kernels.sh
   ```
   Optional overrides: `CARGO_TARGET_DIR` (defaults to `./target-kernels`) and `OUT_DIR` (defaults to `./bin`).

2. Build the host workspace binaries:
   ```bash
   cargo build --release --workspace
   ```

## Usage

### `catrt-server` (Qwen4-35B-A3B NVFP4 TP=2 + DFlash2)

```bash
./target/release/catrt-server \
  --host 0.0.0.0 \
  --port 8010 \
  --model-dir /path/to/qwen4-35b-a3b-nvfp4 \
  --dflash-dir /path/to/qwen4-dflash2 \
  --tokenizer-dir /path/to/tokenizer \
  --cubin ./bin/catrt_kernels_sm70.cubin \
  --kv-blocks 96 \
  --prefix-slots 32 \
  --spec-k 5
```

### `catrt-decide` (`hs-decide-1-flash` slot classifier)

```bash
./target/release/catrt-decide \
  --host 0.0.0.0 \
  --port 8022 \
  --gpu 0 \
  --model-dir /path/to/hs-decide-1-flash \
  --served-model-name hs-decide-1-flash \
  --cubin ./bin/catrt_kernels_sm70.cubin \
  --api-key YOUR_API_KEY
```

### `catrt-modernbert` (`hs-embed-1` / `hs-rerank-1`)

```bash
# Embedding server
./target/release/catrt-modernbert \
  --mode embed \
  --host 0.0.0.0 \
  --port 8092 \
  --gpu 1 \
  --model-dir /path/to/hs-embed-1 \
  --served-model-name hs-embed-1 \
  --cubin ./bin/catrt_kernels_sm70.cubin

# Reranker server
./target/release/catrt-modernbert \
  --mode rerank \
  --host 0.0.0.0 \
  --port 8093 \
  --gpu 1 \
  --model-dir /path/to/hs-rerank-1 \
  --served-model-name hs-rerank-1 \
  --cubin ./bin/catrt_kernels_sm70.cubin
```

## Deployment Templates

Sanitized systemd unit templates are provided in [`deploy/systemd/`](deploy/systemd/):

- `catrt-qwen4.service.example`
- `catrt-decide.service.example`
- `catrt-embed.service.example`
- `catrt-rerank.service.example`

## Notes

- Pre-compiled binaries and cubins are excluded from git; build locally with `./build_kernels.sh` and `cargo build --release --workspace`.
- Model weights are not included.

## License

[MIT](LICENSE)
