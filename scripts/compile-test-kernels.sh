#!/bin/sh
set -eu

root=$(cd "$(dirname "$0")/.." && pwd)
suite="$root/crates/pipeline_tests"
clang=$("$root/scripts/install-clang.sh")

mkdir -p "$suite/ptx"
for source in "$suite"/cuda/*.cu; do
    "$clang" -x cuda --cuda-device-only --cuda-gpu-arch=sm_90 \
        -nocudainc -nocudalib -fms-extensions -Xclang -target-feature -Xclang +ptx86 \
        -include "$suite/cuda/cuda_shim.h" -O2 -g0 -fno-verbose-asm \
        -S "$source" -o "$suite/ptx/$(basename "$source" .cu).ptx"
done
