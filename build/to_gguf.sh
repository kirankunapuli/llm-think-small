#!/usr/bin/env bash
# Convert the merged checkpoint to GGUF and quantise it, so the model runs in Ollama or
# llama.cpp without a Python environment. Expect ~10 minutes on a free Colab CPU runtime.
#
#   OUTTYPE=q8_0 QUANT=q8_0 bash build/to_gguf.sh out/merged out/gguf
#
# Then: hf upload <repo> out/gguf/model-q8_0.gguf model-q8_0.gguf
#
# The conversion needs the checkpoint and the GGUF it writes at the same time, so a 5B model
# wants ~20 GB free before the quantised file even exists. A Kaggle session only has ~20 GB in
# /kaggle/working, which is why this step belongs on a machine with disk to spare:
#   hf download <repo> --local-dir out/merged && bash build/to_gguf.sh out/merged out/gguf
# Two knobs matter here:
#   OUTTYPE=q8_0        write the intermediate straight to 8-bit (half the size, but some
#                       tensors then refuse to requantise, so f16 stays the default)
#   PRUNE_MERGED=1      delete the merged checkpoint once converted; set this when the
#                       merged model is already published
set -euo pipefail

MERGED="${1:-out/merged}"
OUT="${2:-out/gguf}"
LLAMA="${LLAMA_CPP_DIR:-llama.cpp}"
QUANT="${QUANT:-Q4_K_M}"
OUTTYPE="${OUTTYPE:-f16}"
PRUNE_MERGED="${PRUNE_MERGED:-0}"
KEEP_INTERMEDIATE="${KEEP_INTERMEDIATE:-0}"
MODEL_NAME="${MODEL_NAME:-$(basename "$MERGED")}"

for tool in git python cmake; do
  command -v "$tool" >/dev/null || { echo "missing $tool"; exit 1; }
done
[ -f "$MERGED/config.json" ] || { echo "no merged checkpoint at $MERGED; run build/publish.py first"; exit 1; }

mkdir -p "$OUT"

# Allow room for the intermediate, final, and any f16 fallback on the output filesystem.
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
if [ "$MERGED_BYTES" -eq 0 ]; then
  echo "no checkpoint weights found at $MERGED" >&2
  exit 1
fi
case "$OUTTYPE" in
  q8_0|tq1_0|tq2_0) SCALE=0.55 ;;
  f32) SCALE=2.0 ;;
  *) SCALE=1.0 ;;
esac
INTERMEDIATE=$(python -c "print(int($MERGED_BYTES * $SCALE))")
FINAL=$(python -c "print(int($MERGED_BYTES * 0.35))")
NEEDED=$(python - "$INTERMEDIATE" "$FINAL" "$MERGED_BYTES" "$OUTTYPE" "$QUANT" <<'PY'
import sys

intermediate, final, merged = map(int, sys.argv[1:4])
source_type, quant = sys.argv[4:]
estimated = intermediate
if source_type != quant:
    estimated += final
    if source_type != "f16":
        estimated += merged
print(int(estimated * 1.1) + (1 << 30))
PY
)
FREE=$(df -Pk "$OUT" | awk 'NR==2 {printf "%.0f\n", $4 * 1024}')
GB=$(python -c "print(f'{$NEEDED / 1e9:.1f}', f'{$FREE / 1e9:.1f}')" | tr ' ' '/')
echo "writing ${OUTTYPE} into $OUT: need ~${GB%%/*} GB, free ${GB##*/} GB"
if [ "$FREE" -lt "$NEEDED" ]; then
  cat >&2 <<EOF
not enough space in $(cd "$OUT" && pwd).

The checkpoint and its GGUF have to exist at the same time, which is more than a free GPU
session holds. Convert where there is disk instead:

  hf download <repo> --exclude '*.gguf' --local-dir out/merged
  bash build/to_gguf.sh out/merged out/gguf
  hf upload <repo> out/gguf/model-Q4_K_M.gguf model-Q4_K_M.gguf

Direct Q8_0 conversion needs less disk: set OUTTYPE=q8_0 and QUANT=q8_0.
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

if [ "$OUTTYPE" != "$QUANT" ] && [ ! -x "$LLAMA/build/bin/llama-quantize" ]; then
  echo "building llama-quantize"
  cmake -S "$LLAMA" -B "$LLAMA/build" -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release
  cmake --build "$LLAMA/build" --target llama-quantize -j "$(nproc 2>/dev/null || echo 4)"
fi

STAGING=$(mktemp -d "$OUT/.gguf-XXXXXX")
trap 'rm -rf "$STAGING"' EXIT
echo "converting $MERGED to $OUTTYPE"
if ! python "$LLAMA/convert_hf_to_gguf.py" "$MERGED" --outtype "$OUTTYPE" \
    --model-name "$MODEL_NAME" --outfile "$STAGING/model-${OUTTYPE}.gguf"; then
  echo "GGUF conversion failed for $OUTTYPE; check the converter error above" >&2
  exit 1
fi

if [ "$OUTTYPE" = "$QUANT" ]; then
  echo "$OUTTYPE is already $QUANT; skipping llama-quantize"
else
  echo "quantising $OUTTYPE to $QUANT"
  if ! "$LLAMA/build/bin/llama-quantize" "$STAGING/model-${OUTTYPE}.gguf" "$STAGING/model-${QUANT}.gguf" "$QUANT"; then
    # Some tensors are stored already-quantised in a q8_0 file and llama-quantize refuses to
    # requantise them, so an 8-bit intermediate cannot always reach Q4_K_M.
    echo "cannot quantise from $OUTTYPE; converting to f16 and retrying" >&2
    if [ "$OUTTYPE" = "f16" ]; then
      exit 1
    fi
    python "$LLAMA/convert_hf_to_gguf.py" "$MERGED" --outtype f16 \
      --model-name "$MODEL_NAME" --outfile "$STAGING/model-f16.gguf"
    "$LLAMA/build/bin/llama-quantize" "$STAGING/model-f16.gguf" "$STAGING/model-${QUANT}.gguf" "$QUANT"
  fi
fi

if [ "$KEEP_INTERMEDIATE" = "1" ]; then
  mv "$STAGING"/*.gguf "$OUT/"
else
  mv "$STAGING/model-${QUANT}.gguf" "$OUT/"
fi

if [ "$PRUNE_MERGED" = "1" ]; then
  echo "deleting $MERGED after successful conversion"
  rm -rf "$MERGED"
fi

ls -lh "$OUT"
echo
echo "upload: hf upload <repo> $OUT/model-${QUANT}.gguf model-${QUANT}.gguf"
echo "try:    ollama run hf.co/<repo>:${QUANT}"
