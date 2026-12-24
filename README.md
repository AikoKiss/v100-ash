# v100-ash

100% pure-Rust LLM and encoder inference engine with `#![no_std]` `nvptx64-nvidia-cuda` GPU kernels targeting **NVIDIA Volta SM70 (Tesla V100)** Tensor Cores (`HMMA.884`).

~29.8k lines of Rust across 7 workspace crates — zero C/C++ or CUDA C++ source files, zero register spills, zero cloned barriers, and zero PTX panic symbols across all 115 compiled SM70 GPU kernels.

## Workspace Crates

| Crate | Role |
|---|---|
| `catrt-cuda` | Minimal raw `libcuda.so.1` driver bindings (contexts, streams, events, CUDA graphs, pinned/UVA memory, module launch) |
| `catrt-kernels` | `#![no_std]` `nvptx64-nvidia-cuda` GPU kernels compiled with `rustc +nightly` + `ptxas -arch=sm_70 -O3` |
| `catrt-loader` | Memory-mapped safetensors loader with BF16→FP16 conversion and NVFP4 packed weight loading |
| `catrt-model` | TP=2 engine (`Tp2Engine`), DFlash2 draft/verify state, hybrid prefix cache, canonical sampler, and `bench_qwen4` |
| `catrt-server` | OpenAI-compatible Axum HTTP/SSE server for Qwen4-35B-A3B NVFP4 TP=2 + DFlash2 (`N=1..8`) |
| `catrt-decide` | Single-pass `/v1/systemone` slot classifier server for `hs-decide-1-flash` (Qwen3.5-0.8B FP16) |
| `catrt-modernbert` | OpenAI-compatible embedding (`hs-embed-1`) and reranking (`hs-rerank-1`) server for ModernBERT FP16 |

## SM70 Kernel & Engine Highlights

- **Tensor Core FP16 GEMM & Flash Attention** (`mma.sync.aligned.m8n8k4` / `HMMA.884`) with adaptive `32×32`, `64×64`, and L2-swizzled `128×128` (`LDS.128`/`STS.128`) tiles and bank-conflict-free padded shared-memory epilogues across decode, prefill, and encoder paths
- **Overlapped Dual-Stream PCIe P2P || HC Pipeline** 4-slice (`M >= 1024`) / 2-slice (`M >= 256`) asynchronous `p2p_stream` Hardware Copy-Engine transfers with wrap-safe 16-bit sequence signaling overlapped directly with Hyper-Connection (`combine + norm + inj` / `down` / `up_mix`) and PLE compute, plus 4× smaller `[M, 2048]` sharded embedding P2P and final-layer last-token pruning
- **NVFP4 MoE Emulation** with QPN2 decode kernels and adaptive `BM = 16 / 32 / 64`, `BN_half = 64` `LDS.128` HMMA prefill tiling + 256-thread parallel prefix-sum tile planners
- **Hyper-Connections (HC)** pipelined 1-wave packed down/SiLU/inject & up/mix decode kernels, fused `hc_combine_rms_norm_inj_p2p_f16` (computing `w_inj` partial dots while `xn` is hot in registers), L2-pinned `hc_down_silu_hmma_64x128`, and fused `hc_up_mix_hmma_prefill` (eliminating `[M, 8192]` HBM round-trips)
- **Gated DeltaNet (GDN)** exact FP32 recurrent delta-rule short-prefill/decode and zero-bank-conflict WY-representation chunked prefill
- **QSA FP8 Attention** 4-warp causal flash attention, Tensor-Core `qsa_indexer_score_hmma_f16` (16× fewer compressed-K HBM reads), 4-pass 64-bin histogram top-k group expansion, and software-pipelined sparse FP8 attention up to 128K context with rollback-safe raw-K ring snapshots
- **PLE UVA** zero-copy host n-gram table gather directly from pinned host memory + slice-aware parallel dilated causal Conv1D prefill
- **DFlash2 Speculative Decoding & Prefix Caching** TP=2 sharded draft/verify across dense (`<4K`) and sparse (`>=4K`) contexts, startup pre-captured `m = 1..=8` small-M prefill CUDA graphs, deferred final-chunk DFlash2 KV push (emitting the first SSE delta before pushing context KV), bounded `TokenPrefixCache`, and 1-launch GPU slot reset / hybrid prefix-state copy kernels
- **Qwen3.5-0.8B Decide** 4-warp causal gated HMMA.884 flash attention, batched HMMA GDN projections, and static 32K KV pre-allocation
- **ModernBERT** 4-warp variable-length HMMA.884 flash attention (`64`-token BKV tiles) and packed batch token encoding for low-latency embedding and reranking

## Benchmarks (2× Tesla V100-SXM3-32GB, SM70)

All measurements are lossless (32/32 bit-exact determinism and FP16 reference parity).

### `catrt-server` — Qwen4-35B-A3B NVFP4 TP=2 + PLE UVA + DFlash2 (`--spec-k 5`)

| Metric | Result |
|---|---|
| `N=1` / `N=16` / `N=64` TTFT (HTTP SSE) | `8.4 ms` / `18.2 ms` / `26.9 ms` |
| `N=256` / `N=512` / `N=1024` TTFT (HTTP SSE) | `49.6 ms` / `80.2 ms` / `131.7 ms` |
| Uncached prefill `N=2048` / `N=4096` (HTTP SSE) | `226.5 ms` (`9,042 tok/s`) / `466.2 ms` (`8,786 tok/s`) |
| Uncached prefill `N=8192` / `N=16384` (HTTP SSE) | `967.0 ms` (`8,472 tok/s`) / `1,983.1 ms` (`8,262 tok/s`) |
| Warm prefix-cached TTFT (`1500+64` / `4096+64` / `8192+64`) | `30.9 ms` / `29.0 ms` / `30.1 ms` |
| Shared ~2K system prompt `/v1/chat/completions` TTFT | `249.6 ms` cold → `21.5 ms` warm |
| `N=1` decode (`temp=0.0`, B-tree / Python codegen) | `265.1 tok/s` (`AL=3.00`, `11.3 ms/rd`) / `424.3 tok/s` (`AL=4.87`) |
| `N=2` / `N=4` / `N=8` aggregate decode (`temp=0.0`) | `304.4` / `427.2` / `738.3 tok/s` |
| Long-context Needle-in-a-Haystack (24.5K) | `3/3` exact |
| Determinism (`temp=0.0` & seeded `temp=0.7`) | `32/32` bit-exact |

### `catrt-decide` — `hs-decide-1-flash` (Qwen3.5-0.8B FP16, GPU 0)

| Workload | Latency |
|---|---|
| 1 question (short) | `9.0 ms` |
| 12 questions / 2.7k tokens | `159.5 ms` |
| 3 questions / 8k tokens | `414.6 ms` |
| Classification parity | 100% exact (`max prob diff <= 0.0019`) |

### `catrt-modernbert` — `hs-embed-1` & `hs-rerank-1` (ModernBERT FP16, GPU 1)

| Workload | Result |
|---|---|
| Embed (`b=1` / `b=16`, ~500 tokens) | `2.04 ms` / `16.00 ms` (`cosine >= 0.9999997`) |
| Rerank (`b=8`, ~512 tokens) | `11.44 ms` (`max score diff <= 8.4e-6`, exact rank match) |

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
