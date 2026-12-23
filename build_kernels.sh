#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PATH="${HOME}/.cargo/bin:/usr/local/cuda/bin:${PATH}"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-${SCRIPT_DIR}/target-kernels}"
OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/bin}"
mkdir -p "${OUT_DIR}"

cd "${SCRIPT_DIR}/crates/catrt-kernels"
RUSTFLAGS="-C target-cpu=sm_70 -C target-feature=+ptx70" \
  cargo +nightly build --release --target nvptx64-nvidia-cuda -Z build-std=core

PTX="${CARGO_TARGET_DIR}/nvptx64-nvidia-cuda/release/catrt_kernels.ptx"
CUBIN="${OUT_DIR}/catrt_kernels_sm70.cubin"
ptxas -arch=sm_70 -O3 -v "${PTX}" -o "${CUBIN}" 2>&1 | tee "${OUT_DIR}/ptxas.log"
ls -lh "${PTX}" "${CUBIN}"
