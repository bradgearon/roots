#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
upstream="${1:?usage: bash scripts/build-linux-rax.sh /path/to/llama.cpp [build-dir] [cuda-architectures] [jobs]}"
build="${2:-$root/build/rax-linux}"
arch="${3:-120}"
jobs="${4:-2}"
upstream="$(realpath "$upstream")"
pin=8642541b255bfb5dc39cd351a178be09013a55d6
if [[ "$(git -C "$upstream" rev-parse HEAD)" != "$pin" ]] || ! git -C "$upstream" diff --quiet HEAD --; then
  echo "Use a clean llama.cpp checkout at $pin" >&2; exit 1
fi
cmake -S "$root/native/roots-llama" -B "$build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="$arch" \
  -DROOTS_LLAMA_SOURCE="$upstream" \
  -DROOTS_LLAMA_CUDA=ON \
  -DROOTS_LLAMA_VMM=ON \
  -DROOTS_LLAMA_LIVE_GRAPH=ON \
  -DROOTS_LLAMA_RAX_PROBE=ON \
  -DROOTS_LLAMA_RCT_PROBE=OFF \
  -DBUILD_TESTING=ON
cmake --build "$build" --target roots roots-rax-host --parallel "$jobs"
ctest --test-dir "$build" -R "^roots-native-run-cli$" --output-on-failure
printf "Linux native binaries:\n%s/roots\n%s/roots-rax-host\n" "$build" "$build"
