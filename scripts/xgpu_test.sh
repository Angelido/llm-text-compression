#!/usr/bin/env bash
# =============================================================================
# xgpu_test.sh -- cross-GPU portability test
# =============================================================================
# Compresses a small file on one GPU and decompresses it on one or more GPUs, to
# check that the output is bit-exact across devices. One command, no files to prepare.
#
# Usage
#   bash scripts/xgpu_test.sh [rank|ac] [--compress-gpu N] [--decompress-gpus "N M ..."]
#                             [--input FILE] [--model NAME]
#
# Options
#   rank | ac             pipeline to test (default: rank; ac takes about 10 minutes)
#   --compress-gpu N      GPU used to compress (default: 0)
#   --decompress-gpus L   space- or comma-separated GPU list used to decompress
#                         (default: every GPU reported by nvidia-smi)
#   --input FILE          UTF-8 text to compress (default: the first 128 KiB of enwik8_10Mb)
#   --model NAME          Hugging Face model ID (default: $M1B from experiments_env.sh)
#
# Example
#   bash scripts/xgpu_test.sh ac --compress-gpu 0 --decompress-gpus "0 1 2"
#
# Prints one line OK / MISMATCH / FAILED per decompression GPU.
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/experiments_env.sh

KIND=rank; CG=0; DG=(); INPUT=""; MODEL="$M1B"
while [[ $# -gt 0 ]]; do
  case "$1" in
    rank|ac)            KIND="$1"; shift ;;
    --compress-gpu)     CG="$2"; shift 2 ;;
    --decompress-gpus)  IFS=', ' read -r -a DG <<< "$2"; shift 2 ;;
    --input)            INPUT="$2"; shift 2 ;;
    --model)            MODEL="$2"; shift 2 ;;
    -h|--help)          sed -n '2,24p' "$0"; exit 0 ;;
    *) echo "unknown option: $1 (see --help)"; exit 1 ;;
  esac
done
if [[ ${#DG[@]} -eq 0 ]]; then
  n=$(nvidia-smi -L 2>/dev/null | wc -l)
  [[ "$n" -gt 0 ]] || { echo "no GPU found: pass --decompress-gpus"; exit 1; }
  for ((i=0; i<n; i++)); do DG+=("$i"); done
fi

OUT="$OUTPUTS/XGPUt/$KIND"; LOG="$BASE/logs/XGPUt/$KIND"
rm -rf "$OUT"; mkdir -p "$OUT" "$LOG"

if [[ -z "$INPUT" ]]; then
  [[ -f "$E10" ]] || { echo "dataset not found: $E10 (see corpus/README.md) or pass --input"; exit 1; }
  INPUT="$OUT/enwik8_128Kb"
  python3 - "$E10" "$INPUT" <<'PY'
import sys
data = open(sys.argv[1], "rb").read(131072)
open(sys.argv[2], "wb").write(data.decode("utf-8", errors="ignore").encode("utf-8"))
PY
fi

if [[ "$KIND" == ac ]]; then
  opts=(--pipelines ac --ac-coders rans --ac-batch-sizes 8); pat="ac_*.llmac"
else
  opts=(--pipelines rank --rank-encodings expgolomb --batch-sizes 32 --compressors none); pat="rank_*.llm"
fi

echo "== compressing ($KIND) on GPU $CG"
bash scripts/roundtrip_search.sh --gpu "$CG" --experiment XGPUt --inputs "$INPUT" --model "$MODEL" \
  --modes kv "${opts[@]}" --mask-ratios "" --window-sizes 512 --context-tokens 0 \
  --out-dir "$OUT" --log-dir "$LOG" 2>&1 | grep -E "\[C\]|\[D\]|OK:"
F=$(find "$OUT" -name "$pat" | head -1)
[[ -n "$F" ]] || { echo "compression failed: no file in $OUT"; exit 1; }
echo "== file: $F"
for g in "${DG[@]}"; do bash scripts/xgpu_check.sh "$g" "$INPUT" "$F" | sed "s|  /.*||"; done
