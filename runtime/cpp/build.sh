#!/usr/bin/env bash
# Build the YOLOV9 demo. Native build on the board by default (gcc/g++ with
# OpenCV + libbsnnrt); pass a toolchain file for cross builds:
#   bash build.sh                       # native (board)
#   bash build.sh -DCMAKE_TOOLCHAIN_FILE=<file>   # cross (host)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

CC="$(command -v g++ || command -v aarch64-linux-gnu-g++ || true)"
if [ -z "$CC" ]; then
    echo "[Error] no C++ compiler found (g++ / aarch64-linux-gnu-g++)" >&2
    exit 1
fi

cmake -B build -DCMAKE_BUILD_TYPE=Release "$@"
cmake --build build -j"$(nproc)"
echo
echo "[Info] built: $HERE/build/yolov9_demo"
echo "[Info] run:   sh run_demo.sh   (from this directory)"
