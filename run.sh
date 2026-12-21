#!/usr/bin/env bash
# Run the CrowdGPT Rust/CUDA client with the CUDA 12.4 userspace libraries from
# the local crowdgpt venv (the system driver is used for libcuda.so.1).
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
V="${CROWDGPT_NVIDIA_DIR:-$HOME/.local/share/crowdgpt/.venv/lib/python3.11/site-packages/nvidia}"
if [ ! -d "$V/cublas/lib" ] || [ ! -d "$V/cuda_nvrtc/lib" ]; then
  echo "run.sh: CUDA 12.4 Python packages not found under $V" >&2
  echo "set CROWDGPT_NVIDIA_DIR to the site-packages/nvidia directory" >&2
  exit 1
fi
SHIM="$DIR/target/cuda12shim"
mkdir -p "$SHIM"
ln -sf "$V/cuda_nvrtc/lib/libnvrtc.so.12" "$SHIM/libnvrtc.so"
ln -sf "$V/cublas/lib/libcublas.so.12" "$SHIM/libcublas.so"
ln -sf "$V/cublas/lib/libcublasLt.so.12" "$SHIM/libcublasLt.so"
LIBS=""
for d in "$V"/*/lib; do [ -d "$d" ] && LIBS="$LIBS:$d"; done
export LD_LIBRARY_PATH="$SHIM$LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$DIR/target/release/crowdgpt-rs" "$@"
