#!/usr/bin/env bash
# Convert the merged checkpoint to GGUF and quantise it, so the model runs in Ollama or
# llama.cpp without a Python environment. Expect ~10 minutes on a free Colab CPU runtime.
#
#   MODEL_NAME=gemma-3-4b-think-small bash build/to_gguf.sh out/merged out/gguf
#
# Then: hf upload <repo> out/gguf/model-Q4_K_M.gguf model-Q4_K_M.gguf
set -euo pipefail

MERGED="${1:-out/merged}"
OUT="${2:-out/gguf}"
LLAMA="${LLAMA_CPP_DIR:-llama.cpp}"
QUANT="${QUANT:-Q4_K_M}"
MODEL_NAME="${MODEL_NAME:-$(basename "$MERGED")}"

for tool in git python cmake; do
  command -v "$tool" >/dev/null || { echo "missing $tool"; exit 1; }
done
[ -f "$MERGED/config.json" ] || { echo "no merged checkpoint at $MERGED; run build/publish.py first"; exit 1; }

mkdir -p "$OUT"
if [ ! -d "$LLAMA" ]; then
  echo "cloning llama.cpp"
  git clone --depth 1 https://github.com/ggml-org/llama.cpp "$LLAMA"
fi
# A uv-created venv has no pip, so fall back to uv before giving up.
install_py() {
  if command -v uv >/dev/null; then
    uv pip install -q --python "$(command -v python)" "$@"
  else
    python -m pip install -q "$@"
  fi
}
python -c "import gguf" 2>/dev/null || install_py gguf sentencepiece

if [ ! -x "$LLAMA/build/bin/llama-quantize" ]; then
  echo "building llama-quantize"
  cmake -S "$LLAMA" -B "$LLAMA/build" -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release
  cmake --build "$LLAMA/build" --target llama-quantize -j "$(nproc 2>/dev/null || echo 4)"
fi

echo "converting $MERGED to f16"
python "$LLAMA/convert_hf_to_gguf.py" "$MERGED" --outtype f16 \
  --model-name "$MODEL_NAME" --outfile "$OUT/model-f16.gguf"

echo "quantising to $QUANT"
"$LLAMA/build/bin/llama-quantize" "$OUT/model-f16.gguf" "$OUT/model-${QUANT}.gguf" "$QUANT"

ls -lh "$OUT"
echo
echo "upload: hf upload <repo> $OUT/model-${QUANT}.gguf model-${QUANT}.gguf"
echo "try:    ollama run hf.co/<repo>:${QUANT}"
