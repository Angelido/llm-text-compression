#!/usr/bin/env bash
# Decompress, on GPU $1, files that were compressed on another GPU and compare them
# with the original (cross-GPU portability check).
#   bash scripts/xgpu_check.sh <gpu> <original> <compressed file> [more compressed files...]
# Prints one line per file: OK / MISMATCH / FAILED. The pipeline (rank or AC) is
# inferred from the extension (.llmac = AC).
cd "$(dirname "$0")/.."
GPU="$1"; ORIG="$2"; shift 2
for f in "$@"; do
  d=$(dirname "$f"); b=$(basename "$f"); name="${b%.*}_xgpu${GPU}"
  flag=(); [[ "$b" == *.llmac ]] && flag=(--ac)
  rm -f "$d/$name"
  if CUDA_VISIBLE_DEVICES="$GPU" uv run src/main.py -D "${flag[@]}" --base-dir "$d" --input-file "$b" \
        --output-dir "$d" --output-file "$name" --force-overwrite-output --verbose 2 -l "$d/${name}.log" -f > /dev/null 2>&1; then
    if cmp -s "$ORIG" "$d/$name"; then echo "OK        gpu$GPU  $f"; else echo "MISMATCH  gpu$GPU  $f"; fi
  else
    echo "FAILED    gpu$GPU  $f"
  fi
  rm -f "$d/$name" "$d/${name}.log"
done
