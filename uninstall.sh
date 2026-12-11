#!/bin/zsh
set -eu

lmstudio_backends="${LMSTUDIO_BACKENDS_DIR:-$HOME/.lmstudio/extensions/backends}"
target_dir="$lmstudio_backends/vllm-metal-mac-arm64-apple-metal-advsimd-0.34.0"

if [[ -d "$target_dir" ]]; then
  rm -rf "$target_dir"
  echo "Removed vLLM-Metal runtime extension from: $target_dir"
else
  echo "Nothing to remove: $target_dir does not exist."
fi
