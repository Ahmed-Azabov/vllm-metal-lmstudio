#!/bin/zsh
set -eu

script_dir="$(cd "$(dirname "$0")" && pwd)"
ext_src="$script_dir/extension"
lmstudio_backends="${LMSTUDIO_BACKENDS_DIR:-$HOME/.lmstudio/extensions/backends}"
target_dir="$lmstudio_backends/vllm-metal-mac-arm64-apple-metal-advsimd-0.34.0"

python_bin="${VLLM_METAL_PYTHON:-}"
if [[ -z "$python_bin" ]]; then
  for candidate in \
    "/opt/homebrew/opt/vllm-metal/libexec/bin/python3" \
    "/usr/local/opt/vllm-metal/libexec/bin/python3" \
    "/opt/homebrew/Cellar/vllm-metal/0.34.0/libexec/bin/python3.12"; do
    if [[ -x "$candidate" ]]; then
      python_bin="$candidate"
      break
    fi
  done
fi

if [[ -z "$python_bin" || ! -x "$python_bin" ]]; then
  echo "Error: vllm-metal Python executable not found." >&2
  echo "Install vllm-metal first: brew install vllm-metal" >&2
  exit 1
fi

bindings_src="${LMSTUDIO_BINDINGS_SRC:-}"
if [[ -z "$bindings_src" ]]; then
  for candidate in "$lmstudio_backends"/omlx-mac-arm64-*/liblmstudio_bindings.node(N); do
    bindings_src="$candidate"
  done
fi

if [[ -z "$bindings_src" || ! -f "$bindings_src" ]]; then
  echo "Error: liblmstudio_bindings.node not found under $lmstudio_backends/omlx-mac-arm64-*" >&2
  echo "Install the oMLX runtime in LM Studio (Runtime Manager) first, then re-run ./install.sh." >&2
  exit 1
fi

if [[ -e "$target_dir" ]]; then
  echo "Updating existing installation at $target_dir"
  rm -rf "$target_dir"
fi

mkdir -p "$target_dir"
cp -R "$ext_src/"* "$target_dir/"
cp "$bindings_src" "$target_dir/liblmstudio_bindings.node"
chmod +x "$target_dir/bin/vllm-metal-lmstudio"

echo "Installed vLLM-Metal runtime extension to: $target_dir"
echo "Using bindings from: $bindings_src"
echo "Using vLLM-Metal Python: $python_bin"
echo "Restart LM Studio (or run 'lms daemon down && lms daemon up') to discover the runtime."
