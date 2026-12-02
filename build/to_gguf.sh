#!/usr/bin/env bash
# Convert the merged checkpoint to GGUF and quantise it, so the model runs in Ollama or
# llama.cpp without a Python environment. Expect ~10 minutes on a free Colab CPU runtime.
#
#   MODEL_NAME=gemma-3-4b-think-small bash build/to_gguf.sh out/merged out/gguf
#
# Then: hf upload <repo> out/gguf/model-Q4_K_M.gguf model-Q4_K_M.gguf
#
# A Kaggle session only has ~20 GB in /kaggle/working, which is not enough for a 5B f16
# checkpoint plus its f16 GGUF. Two knobs keep the peak down:
#   OUTTYPE=q8_0        write the half-precision intermediate straight to 8-bit (default)
#   PRUNE_MERGED=1      delete the merged checkpoint once converted; set this when the
#                       merged model is already published, and it frees ~10 GB
set -euo pipefail

MERGED="${1:-out/merged}"
OUT="${2:-out/gguf}"
LLAMA="${LLAMA_CPP_DIR:-llama.cpp}"
QUANT="${QUANT:-Q4_K_M}"
OUTTYPE="${OUTTYPE:-q8_0}"
PRUNE_MERGED="${PRUNE_MERGED:-0}"
KEEP_INTERMEDIATE="${KEEP_INTERMEDIATE:-0}"
MODEL_NAME="${MODEL_NAME:-$(basename "$MERGED")}"

for tool in git python cmake; do
  command -v "$tool" >/dev/null || { echo "missing $tool"; exit 1; }
done
[ -f "$MERGED/config.json" ] || { echo "no merged checkpoint at $MERGED; run build/publish.py first"; exit 1; }

mkdir -p "$OUT"

# f16 stores two bytes per parameter and q8_0 stores about one, so the merged checkpoint's
# size is a good guess for f16 and half of it for q8_0.
MERGED_BYTES=$(python - "$MERGED" <<'PY'
import os, sys
total = 0
for root, _, files in os.walk(sys.argv[1]):
    for name in files:
        if name.endswith((".safetensors", ".bin")):
            total += os.path.getsize(os.path.join(root, name))
print(total)
PY
)
case "$OUTTYPE" in
  q8_0|tq1_0|tq2_0) SCALE=0.55 ;;
  f32) SCALE=2.0 ;;
  *) SCALE=1.0 ;;
esac
NEEDED=$(python -c "print(int($MERGED_BYTES * $SCALE * 1.1) + (1 << 30))")
FREE=$(df -Pk "$OUT" | awk 'NR==2 {print $4 * 1024}')
GB=$(python -c "print(f'{$NEEDED / 1e9:.1f}', f'{$FREE / 1e9:.1f}')" | tr ' ' '/')
echo "writing ${OUTTYPE} into $OUT: need ~${GB%%/*} GB, free ${GB##*/} GB"
if [ "$FREE" -lt "$NEEDED" ]; then
  cat >&2 <<EOF
not enough space in $(cd "$OUT" && pwd).

Free the merged checkpoint after conversion with PRUNE_MERGED=1 (only when it is already
published), drop old checkpoints with "rm -rf out/tuned/checkpoint-*", or convert elsewhere
and copy the result back.
EOF
  exit 1
fi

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

echo "converting $MERGED to $OUTTYPE"
if ! python "$LLAMA/convert_hf_to_gguf.py" "$MERGED" --outtype "$OUTTYPE" \
    --model-name "$MODEL_NAME" --outfile "$OUT/model-${OUTTYPE}.gguf"; then
  echo "$OUTTYPE is not available for this architecture; converting to f16 instead" >&2
  OUTTYPE=f16
  python "$LLAMA/convert_hf_to_gguf.py" "$MERGED" --outtype f16 \
    --model-name "$MODEL_NAME" --outfile "$OUT/model-f16.gguf"
fi

if [ "$PRUNE_MERGED" = "1" ]; then
  echo "deleting $MERGED, which the GGUF no longer needs"
  rm -rf "$MERGED"
fi

if [ "$OUTTYPE" = "$QUANT" ]; then
  echo "$OUTTYPE is already $QUANT; skipping llama-quantize"
else
  echo "quantising $OUTTYPE to $QUANT"
  "$LLAMA/build/bin/llama-quantize" "$OUT/model-${OUTTYPE}.gguf" "$OUT/model-${QUANT}.gguf" "$QUANT"
  if [ "$KEEP_INTERMEDIATE" != "1" ] && [ "$OUTTYPE" != "$QUANT" ]; then
    rm -f "$OUT/model-${OUTTYPE}.gguf"
  fi
fi

ls -lh "$OUT"
echo
echo "upload: hf upload <repo> $OUT/model-${QUANT}.gguf model-${QUANT}.gguf"
echo "try:    ollama run hf.co/<repo>:${QUANT}"
