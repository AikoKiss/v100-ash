# v100-ash

100% pure-Rust LLM and encoder inference engine with `#![no_std]` `nvptx64-nvidia-cuda` GPU kernels targeting **NVIDIA Volta SM70 (Tesla V100)** Tensor Cores (`HMMA.884`).

~35.8k lines of Rust across 7 workspace crates — zero C/C++ or CUDA C++ source files, zero compiler warnings, zero register spills, zero PTX panic symbols, and zero `compute-sanitizer` (`memcheck` / `synccheck`) errors across all 146 compiled SM70 GPU kernels.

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

- **Tensor Core FP16 GEMM (`HMMA.884`)**: XOR-swizzled bank-conflict-free `32×32`, `64×64_v2`, `64×64_splitk_v2`, and 4-warp `128×128_w64x64` tiles with 128-bit `LDS.128`/`STS.128` shared-memory pipelines and adaptive per-shape dispatch across decode, prefill, and encoder servers
- **Overlapped Dual-Stream PCIe P2P || HC Pipeline**: 4-slice (`M >= 1024`) / 2-slice (`M >= 256`) asynchronous `p2p_stream` Hardware Copy-Engine transfers with wrap-safe 16-bit sequence signaling overlapped directly with Hyper-Connection and PLE compute, plus 4× smaller `[M, 2048]` sharded embedding P2P and final-layer last-token pruning
- **NVFP4 MoE Emulation**: Decode `w13_swiglu_v3_m8` + `router_shared_gu_v2_m8` kernels and XOR-swizzled adaptive `BM = 16 / 32 / 64` `v2` HMMA prefill tiles with 256-thread parallel prefix-sum tile planners
- **Hyper-Connections (HC)**: Fast decode `hc_down_silu_inj_fast_m8` & `hc_up_mix_m8_packed_bn8`, fused `hc_combine_rms_norm_inj_p2p_f16`, L2-pinned `hc_down_silu_hmma_64x128`, and XOR-swizzled `hc_up_mix_hmma_{32x32,64x64}_v2` eliminating `[M, 8192]` HBM round-trips
- **Gated DeltaNet (GDN)**: Exact FP32 recurrent delta-rule short-prefill/decode and zero-bank-conflict `v2` WY-representation chunked prefill (`prep_qkv_gate_v2`, `prep_ap_sm70_v2`, `recurrent_sm70_v2`, `gated_rmsnorm_v2` / `q35_gdn_chunk_silu_rmsnorm_v2`)
- **QSA FP8 Attention (Dense & 128K Sparse)**:
  - **Split-KV `HMMA.884` FlashDecoding** (dense causal + sparse top-k, 8-head shared KV, dynamic `active_splits` trimming + direct `pos < 32` fast path, up to ~20× faster than scalar decode at 1K–4K context)
  - Persistent `qsa_indexer_score_m8_f16` (dynamic `max_vis_g` loop, 6× fewer compressed-K HBM reads in DFlash2), XOR-swizzled `qsa_indexer_score_hmma_v2_f16`, `qsa_topk_groups_expand_v2_i32`, and software-pipelined `qsa_fp8_sparse_attn_hmma_v2_f16` with rollback-safe raw-K ring snapshots
- **PLE UVA**: Zero-copy host n-gram table gather directly from pinned host memory + slice-aware parallel dilated causal Conv1D prefill
- **DFlash2 Speculative Decoding & Low-Latency Serving**:
  - **Split-KV `HMMA.884` Sliding-Window GQA Attention** (`dflash_sliding_attn_splitkv_hmma_f16` + `reduce`, 16-query shared KV, `active_splits == 1` direct epilogue, saving ~1 ms/round at `>=2K` context for both `N=1` and `N=2` batched DFlash2)
  - Single-sync fused Draft→Verify CUDA graphs (`dflash_draft_to_verify_toks_i32`), 256-candidate GPU sampling filter, startup pre-captured `m = 1..=8` small-M prefill CUDA graphs, deferred final-chunk DFlash2 KV push, bounded `TokenPrefixCache`, page-locked `PinnedHostMeta` staging, and `TCP_NODELAY`
- **Qwen3.5-0.8B Decide (`catrt-decide`)**: Barrier-trimmed 4-warp causal gated `HMMA.884` FlashAttention, `v2` chunked GDN + `q35_gdn_chunk_silu_rmsnorm_v2`, 2 contiguous GDN state slabs (2 vs 36 memsets/req), static 32K KV pre-allocation, and pinned host staging
- **ModernBERT (`catrt-modernbert`)**: Paired 32-bit `s_p` 4-warp variable-length `HMMA.884` FlashAttention, zero-SMEM RoPE, empirically tuned `32×32`/`64×64_v2`/`128×128_w64x64` GEMMs, and pinned host staging

## Benchmarks (2× Tesla V100-SXM3-32GB, SM70)

All measurements are 100% lossless (`32/32` bit-exact determinism at `temp=0.0` and seeded `temp=0.7`, exact FP16 reference parity, `0` garbled outputs across dense and 4K→sparse transitions).

### `catrt-server` — Qwen4-35B-A3B NVFP4 TP=2 + PLE UVA + DFlash2 (`--spec-k 5`)

| Metric | Result |
|---|---|
| `N=1` / `N=16` / `N=64` TTFT (HTTP SSE) | `7.9 ms` / `16.6 ms` / `23.6 ms` |
| `N=128` / `N=256` / `N=512` / `N=1024` TTFT | `30.9 ms` / `42.0 ms` (`6,095 tok/s`) / `69.6 ms` (`7,356 tok/s`) / `110.3 ms` (`9,284 tok/s`) |
| Uncached prefill `N=2048` / `N=4096` (HTTP SSE) | `185.5 ms` (`11,040 tok/s`) / `386.0 ms` (`10,611 tok/s`) |
| Uncached prefill `N=8192` / `N=16384` (HTTP SSE) | `791.0 ms` (`10,357 tok/s`) / `1,606.3 ms` (`10,200 tok/s`) |
| Warm prefix-cached TTFT (`1500+64` / `4096+64` / `8192+64`) | `26.6 ms` / `26.4 ms` / `28.4 ms` |
| `N=1` decode (`temp=0.0` / `temp=1.0`, 256 tok) | `295.7 tok/s` (`AL=3.23`, `ttft=25.0 ms`) / `263.0 tok/s` (`AL=3.13`, `ttft=24.7 ms`) |
| Long-context decode (`ctx=64` / `2K` / `3.5K` / `8K` / `16K`, `temp=0.0`) | `536.7` / `525.5` / `511.6` / `456.0` / `450.7 tok/s` |
| Concurrent aggregate decode `N=1` / `N=2` / `N=4` / `N=8` (`temp=0.0`) | `232.0` / `334.3` / `468.4` / `789.1 tok/s` |
| Concurrent aggregate decode `N=1` / `N=2` / `N=4` / `N=8` (`temp=0.7`) | `222.1` / `302.7` / `462.0` / `713.2 tok/s` |
| Long-context Needle-in-a-Haystack (24.5K) | `3/3` exact |
| 4K dense→sparse boundary crossing (`4046 → 4196`) | Coherent pass (`temp=0.0` & seeded `temp=0.7`) |
| Determinism (`temp=0.0` & seeded `temp=0.7`) | `32/32` bit-exact |

### `catrt-decide` — `hs-decide-1-flash` (Qwen3.5-0.8B FP16, GPU 0, `/v1/systemone`)

| Workload (3 questions) | Median (Min) Latency |
|---|---|
| Short (~191 tokens) | `10.21 ms` (`9.46 ms`) |
| Medium (~879 tokens) | `23.06 ms` (`22.55 ms`) |
| Long (~3,572 tokens) | `89.24 ms` (`88.72 ms`) |
| Classification parity | 100% exact choices (`max prob/score diff <= 8.5e-4`) |

### `catrt-modernbert` — `hs-embed-1` & `hs-rerank-1` (ModernBERT FP16, GPU 1)

| Workload | Result |
|---|---|
| `hs-embed-1` (`B=1` / `B=8` / `B=16` / `B=64`, HTTP) | `2.90 ms` / `3.82 ms` / `4.48 ms` / `8.47 ms` (`0.00e+00` bit-exact parity) |
| `hs-rerank-1` (`B=1` / `B=8` / `B=16` / `B=64`, HTTP) | `3.04 ms` / `3.87 ms` / `4.40 ms` / `8.22 ms` (`0.00e+00` bit-exact, 100% rank match) |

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
