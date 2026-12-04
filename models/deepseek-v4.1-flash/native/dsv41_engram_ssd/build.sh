#!/usr/bin/env bash
# Build libdsv41_cuda.so (O_DIRECT + Linux AIO direct-I/O helper for Engram).
# Reads Engram rows straight from the checkpoint safetensors on disk instead of
# materialising the whole table in host RAM.
#
# Usage:
#   bash build.sh [OUT_DIR] [SRC_CPP]
# Defaults: OUT_DIR = $VLLM_PKG_DIR/models/deepseek_v41/common
#           SRC_CPP = $(dirname)/engram_ssd.cpp
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OUT="${1:-${HERE}/../../vllm-src/vllm/models/deepseek_v41/common}"
SRC="${2:-${HERE}/engram_ssd.cpp}"
mkdir -p "$OUT"
CXX=${CXX:-g++}
CUDA_INC="${CUDA_HOME:-/usr/local/cuda}/include"
CUDA_LIB="${CUDA_HOME:-/usr/local/cuda}/lib64"
"$CXX" -O2 -shared -fPIC -std=c++17 \
    "${SRC}" \
    -I"${CUDA_INC}" \
    -L"${CUDA_LIB}" -lcudart \
    -o "${OUT}/libdsv41_cuda.so"
echo "built ${OUT}/libdsv41_cuda.so"
nm -D "${OUT}/libdsv41_cuda.so" 2>/dev/null | grep dsv41_engram_ssd_ || true
