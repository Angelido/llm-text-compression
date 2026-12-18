#!/usr/bin/env bash
# =============================================================================
# sanity_check_archive.sh  —  Multi-file archive (.llma) correctness suite
# =============================================================================
#
# Runs a small set of compress → decompress / list / extract experiments that
# cover the archive pipeline (rank and AC) without repeating the exhaustive
# single-file tests already in sanity_check.sh.
#
# Tests
# -----
#   L1.  Rank archive — compress dir → decompress all → lossless (all files)
#   L2.  Rank archive — list (--list) → filenames appear in output
#   L3.  Rank archive — extract by name → single file lossless
#   L4.  Rank archive — extract by index → single file lossless
#   L5.  AC archive   — compress dir → decompress all → lossless (all files)
#   L6.  AC archive   — extract by name → single file lossless
#   L7.  Rank archive + LoRA — compress with --lora-train → decompress all → lossless
#   L8.  Rank archive + KV   — compress with --kv → decompress all → lossless
#   L9.  AC archive   + KV   — compress with --kv → decompress all → lossless
#   L10. AC archive   + LoRA — compress with --lora-train → decompress all → lossless
#   L11. Rank archive cross-file batching — 10 files, BS=CF_BS, roundtrip + subset extract
#   L12. AC archive   cross-file batching — 10 files, BS=CF_BS, roundtrip + subset extract
#
# 14 checks in total: L1–L12, plus a separate subset-extraction check in L11 and
# L12. A non-zero exit code means at least one check failed.
#
# Cross-file batching (L11/L12): a 10-file corpus is split from the input.
# Each batch of CF_BS windows is drawn from the global pool across all files,
# guaranteeing that every batch contains windows from multiple files.
# After the full roundtrip, files at indices 0, 4, 9 are individually extracted
# and verified to test the seek-table random access path.
#
# Corpus A (3 files, used by L1-L10) and corpus B (10 files, used by L11-L12)
# are both built automatically from the input file.
#
# Usage
# -----
#   bash scripts/sanity_check_archive.sh [options]
#   nohup bash scripts/sanity_check_archive.sh --gpu 0 > results/logs/sanity_archive.log 2>&1 &
#
# Options
# -------
#   --gpu      ID    CUDA device index                   (default: 0)
#   --input    FILE  input UTF-8 text file               (default: see CONFIGURE)
#   --model    NAME  HuggingFace model ID                (default: see CONFIGURE)
#   --tokenizer NAME tokenizer ID                        (default: same as MODEL)
#   --dtype    T     bfloat16 | float16 | float32        (default: bfloat16)
#   -w, --window-size  N  tokens per window              (default: 256)
#   -b, --batch-size   N  windows per batch              (default: 64)
#   --out-dir  DIR   archives, test corpora and decompressed files (default: see CONFIGURE)
#   --log-dir  DIR   per-test log directory              (default: see CONFIGURE)
#   --results-dir DIR  CSV results directory             (default: see CONFIGURE)
#   --progress         show tqdm progress bars           (default: off)
#   --stop-on-fail     exit immediately on first failure (default: off)
# =============================================================================

set -uo pipefail

# =============================================================================
# CONFIGURE — edit these defaults to match your environment
# =============================================================================
GPU_ID=0
INPUT="corpus/text/enwik8_1Mb"        # UTF-8 text file, split into the test corpora (default: first 1 MiB of enwik8; a ~100 KB file is faster)
MODEL="meta-llama/Llama-3.2-1B"      # HuggingFace model ID or local path
TOKENIZER=""                          # tokenizer ID (empty = same as MODEL)
DTYPE="bfloat16"
DEVICE="cuda"
WS=256                                # tokens per window
BS=64                                 # windows per batch

OUT_DIR="outputs/sanity_archive"      # archives, test corpora and decompressed files land here
LOG_DIR="results/logs/sanity_archive" # one log file per test (compress + decompress)
RESULTS_DIR="results/csv/sanity_archive"  # results.csv and timings.csv
CF_BS=4         # batch size for cross-file batching tests (L11/L12); keep small
                # so each batch is guaranteed to contain windows from multiple files
# =============================================================================

PROGRESS=false
STOP_ON_FAIL=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpu)            GPU_ID="$2";      shift 2 ;;
        --input)          INPUT="$2";       shift 2 ;;
        --model)          MODEL="$2";       shift 2 ;;
        --tokenizer)      TOKENIZER="$2";   shift 2 ;;
        --dtype)          DTYPE="$2";       shift 2 ;;
        -w|--window-size) WS="$2";          shift 2 ;;
        -b|--batch-size)  BS="$2";          shift 2 ;;
        --out-dir)        OUT_DIR="$2";     shift 2 ;;
        --log-dir)        LOG_DIR="$2";     shift 2 ;;
        --results-dir)    RESULTS_DIR="$2"; shift 2 ;;
        --progress)       PROGRESS=true;    shift 1 ;;
        --stop-on-fail)   STOP_ON_FAIL=true; shift 1 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

if [[ ! -f "$INPUT" ]]; then
    echo "ERROR: input file '$INPUT' not found."
    echo "  Set --input to a UTF-8 text file (~100 KB recommended),"
    echo "  or edit the CONFIGURE section at the top of this script."
    exit 1
fi

INPUT_BYTES=$(wc -c < "$INPUT")
_tok="${TOKENIZER:-$MODEL}"

mkdir -p "$OUT_DIR" "$LOG_DIR" "$RESULTS_DIR"

PASS=0
FAIL=0
SUMMARY=()

# =============================================================================
#  Helpers
# =============================================================================

_fail() {
    FAIL=$(( FAIL + 1 ))
    SUMMARY+=("FAIL  $1")
    if $STOP_ON_FAIL; then
        echo "  Stopping on first failure."
        _print_summary
        exit 1
    fi
}

_pass() {
    PASS=$(( PASS + 1 ))
    SUMMARY+=("PASS  $1")
}

_print_summary() {
    echo ""
    echo "═══════════════════════════════════════════════════════════════"
    echo "  ARCHIVE SANITY CHECK RESULTS"
    echo "═══════════════════════════════════════════════════════════════"
    for line in "${SUMMARY[@]}"; do
        printf "  %s\n" "$line"
    done
    echo "───────────────────────────────────────────────────────────────"
    printf "  PASS: %d   FAIL: %d   TOTAL: %d   (%s)\n" \
        "$PASS" "$FAIL" "$(( PASS + FAIL ))" "$(date '+%H:%M:%S')"
    echo "═══════════════════════════════════════════════════════════════"
    echo ""
}

_extra_runtime=()
$PROGRESS && _extra_runtime+=(--progress)

# =============================================================================
#  Header
# =============================================================================
echo ""
echo "═══════════════════════════════════════════════════════════════"
echo "  LLM Compression — Archive Sanity Check Suite"
printf "  Input       : %s  (%d bytes)\n" "$INPUT" "$INPUT_BYTES"
printf "  Model       : %s  [%s]\n" "$MODEL" "$DTYPE"
printf "  Device      : %s:%s   window=%s   batch=%s\n" "$DEVICE" "$GPU_ID" "$WS" "$BS"
printf "  Outputs     : %s/\n" "$OUT_DIR"
printf "  Logs        : %s/\n" "$LOG_DIR"
printf "  Results CSV : %s/\n" "$RESULTS_DIR"
printf "  Start       : %s\n" "$(date '+%Y-%m-%d %H:%M:%S')"
echo "═══════════════════════════════════════════════════════════════"

# =============================================================================
#  Build corpus A (3 files) — used by L1-L10
# =============================================================================
CORPUS_DIR="${OUT_DIR}/corpus"
mkdir -p "$CORPUS_DIR"

python3 - "$INPUT" "$CORPUS_DIR" 3 <<'PYEOF'
import sys, pathlib

text  = open(sys.argv[1], encoding="utf-8", errors="replace").read()
n     = len(text)
n_parts = int(sys.argv[3])
cuts  = [i * n // n_parts for i in range(1, n_parts)]
parts, prev = [], 0
for c in cuts:
    parts.append(text[prev:c]); prev = c
parts.append(text[prev:])
dst = pathlib.Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)
for i, p in enumerate(parts, 1):
    fname = f"file_{i:02d}.txt"
    (dst / fname).write_text(p, encoding="utf-8")
    print(f"  corpus: {fname}  ({len(p.encode())} bytes)")
PYEOF

if [[ ! -f "${CORPUS_DIR}/file_01.txt" ]]; then
    echo "ERROR: failed to create corpus files."
    exit 1
fi

# =============================================================================
#  Build corpus B (10 files) — used by L11-L12 (cross-file batching)
# =============================================================================
CF_CORPUS_DIR="${OUT_DIR}/corpus_cf"
mkdir -p "$CF_CORPUS_DIR"

python3 - "$INPUT" "$CF_CORPUS_DIR" 10 <<'PYEOF'
import sys, pathlib

text  = open(sys.argv[1], encoding="utf-8", errors="replace").read()
n     = len(text)
n_parts = int(sys.argv[3])
cuts  = [i * n // n_parts for i in range(1, n_parts)]
parts, prev = [], 0
for c in cuts:
    parts.append(text[prev:c]); prev = c
parts.append(text[prev:])
dst = pathlib.Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)
for i, p in enumerate(parts, 1):
    fname = f"file_{i:02d}.txt"
    (dst / fname).write_text(p, encoding="utf-8")
    print(f"  corpus_cf: {fname}  ({len(p.encode())} bytes)")
PYEOF

if [[ ! -f "${CF_CORPUS_DIR}/file_01.txt" ]]; then
    echo "ERROR: failed to create cross-file corpus."
    exit 1
fi

echo ""

# =============================================================================
#  L1. Rank archive — compress dir → decompress all → lossless
# =============================================================================
echo "───────────────────────────────────────────────────────────────"
printf "  [%s]  L1  rank archive — full roundtrip (all files)\n" "$(date '+%H:%M:%S')"
echo "───────────────────────────────────────────────────────────────"

_l1_archive="${OUT_DIR}/rank_l1.llma"
_l1_dec="${OUT_DIR}/rank_l1_dec"
rm -f "${_l1_archive}"; rm -rf "${_l1_dec}"   # no stale results from a previous run

printf "  [C] compressing corpus dir …\n"
if CUDA_VISIBLE_DEVICES="$GPU_ID" uv run src/main.py -C \
        --base-dir     "$OUT_DIR"                        \
        --input-file   "corpus"                          \
        --model-name   "$MODEL"                          \
        --tokenizer-name "$_tok"                         \
        --dtype        "$DTYPE"                          \
        --device       "$DEVICE"                         \
        -b "$BS" -w "$WS"                                \
        --output-file  "${OUT_DIR}/rank_l1.llma"           \
        --save-results --save-results-base-dir "$RESULTS_DIR" \
        --trust-remote-code                              \
        --force-overwrite-output                         \
        --verbose 2 -l "${LOG_DIR}/l1_C.log" -f         \
        "${_extra_runtime[@]}"                           \
        > /dev/null 2>&1; then
    printf "  [C] OK   rank_l1.llma  (%d bytes)\n" "$(wc -c < "$_l1_archive")"
else
    printf "  [C] FAILED  →  %s\n" "${LOG_DIR}/l1_C.log"
    _fail "L1  rank_archive_roundtrip  [compress failed]"
    _l1_archive=""
fi

if [[ -n "${_l1_archive:-}" && -f "$_l1_archive" ]]; then
    mkdir -p "$_l1_dec"
    printf "  [D] decompressing all files …\n"
    if CUDA_VISIBLE_DEVICES="$GPU_ID" uv run src/main.py -D \
            --base-dir     "$OUT_DIR"                        \
            --input-file   "$(basename "$_l1_archive")"      \
            --output-dir   "$_l1_dec"                        \
            --trust-remote-code                              \
            --force-overwrite-output                         \
            --verbose 2 -l "${LOG_DIR}/l1_D.log" -f         \
            "${_extra_runtime[@]}"                           \
            > /dev/null 2>&1; then
        _all_ok=true
        for _f in file_01.txt file_02.txt file_03.txt; do
            if ! diff -q "${CORPUS_DIR}/${_f}" "${_l1_dec}/${_f}" > /dev/null 2>&1; then
                printf "  [✗] MISMATCH: %s\n" "$_f"
                _all_ok=false
            fi
        done
        if $_all_ok; then
            printf "  [✓] all 3 files lossless OK\n"
            _pass "L1  rank_archive_roundtrip  [all files lossless]"
        else
            _fail "L1  rank_archive_roundtrip  [content mismatch]"
        fi
    else
        printf "  [D] FAILED  →  %s\n" "${LOG_DIR}/l1_D.log"
        _fail "L1  rank_archive_roundtrip  [decompress failed]"
    fi
fi

# =============================================================================
#  L2. Rank archive — list (--list) → filenames present in output
# =============================================================================
echo ""
echo "───────────────────────────────────────────────────────────────"
printf "  [%s]  L2  rank archive — list contents\n" "$(date '+%H:%M:%S')"
echo "───────────────────────────────────────────────────────────────"

if [[ -n "${_l1_archive:-}" && -f "$_l1_archive" ]]; then
    _list_out="${LOG_DIR}/l2_list.txt"
    if CUDA_VISIBLE_DEVICES="$GPU_ID" uv run src/main.py -L \
            --base-dir   "$OUT_DIR"                          \
            --input-file "$(basename "$_l1_archive")"        \
            --trust-remote-code                              \
            > "$_list_out" 2>&1; then
        _found=0
        for _f in file_01.txt file_02.txt file_03.txt; do
            grep -q "$_f" "$_list_out" && (( _found++ )) || true
        done
        if [[ $_found -eq 3 ]]; then
            printf "  [✓] all 3 filenames listed OK\n"
            _pass "L2  rank_archive_list  [all filenames present]"
        else
            printf "  [✗] only %d/3 filenames found in list output\n" "$_found"
            _fail "L2  rank_archive_list  [missing filenames]"
        fi
    else
        printf "  [✗] list command FAILED  →  %s\n" "$_list_out"
        _fail "L2  rank_archive_list  [command failed]"
    fi
else
    printf "  [P] SKIPPED — L1 archive not available\n"
    SUMMARY+=("SKIP  L2  rank_archive_list  [L1 failed]")
fi

# =============================================================================
#  L3. Rank archive — extract by name → single file lossless
# =============================================================================
echo ""
echo "───────────────────────────────────────────────────────────────"
printf "  [%s]  L3  rank archive — extract by name (file_02.txt)\n" "$(date '+%H:%M:%S')"
echo "───────────────────────────────────────────────────────────────"

if [[ -n "${_l1_archive:-}" && -f "$_l1_archive" ]]; then
    _l3_out="${OUT_DIR}/l3_extracted_file2.txt"
    rm -f "${_l3_out}"
    if CUDA_VISIBLE_DEVICES="$GPU_ID" uv run src/main.py -D \
            --base-dir     "$OUT_DIR"                        \
            --input-file   "$(basename "$_l1_archive")"      \
            --output-dir   "$OUT_DIR"                        \
            --output-file  "l3_extracted_file2.txt"          \
            --extract-file "file_02.txt"                      \
            --trust-remote-code                              \
            --force-overwrite-output                         \
            --verbose 2 -l "${LOG_DIR}/l3_D.log" -f         \
            "${_extra_runtime[@]}"                           \
            > /dev/null 2>&1; then
        if diff -q "${CORPUS_DIR}/file_02.txt" "$_l3_out" > /dev/null 2>&1; then
            printf "  [✓] file_02.txt extracted lossless OK\n"
            _pass "L3  rank_archive_extract_name  [file_02.txt lossless]"
        else
            printf "  [✗] extracted file does not match original\n"
            _fail "L3  rank_archive_extract_name  [content mismatch]"
        fi
    else
        printf "  [✗] extract FAILED  →  %s\n" "${LOG_DIR}/l3_D.log"
        _fail "L3  rank_archive_extract_name  [command failed]"
    fi
else
    printf "  [P] SKIPPED — L1 archive not available\n"
    SUMMARY+=("SKIP  L3  rank_archive_extract_name  [L1 failed]")
fi

# =============================================================================
#  L4. Rank archive — extract by index → single file lossless
# =============================================================================
echo ""
echo "───────────────────────────────────────────────────────────────"
printf "  [%s]  L4  rank archive — extract by index (0 → file_01.txt)\n" "$(date '+%H:%M:%S')"
echo "───────────────────────────────────────────────────────────────"

if [[ -n "${_l1_archive:-}" && -f "$_l1_archive" ]]; then
    _l4_out="${OUT_DIR}/l4_extracted_idx0.txt"
    rm -f "${_l4_out}"
    if CUDA_VISIBLE_DEVICES="$GPU_ID" uv run src/main.py -D \
            --base-dir     "$OUT_DIR"                        \
            --input-file   "$(basename "$_l1_archive")"      \
            --output-dir   "$OUT_DIR"                        \
            --output-file  "l4_extracted_idx0.txt"           \
            --extract-file "0"                               \
            --trust-remote-code                              \
            --force-overwrite-output                         \
            --verbose 2 -l "${LOG_DIR}/l4_D.log" -f         \
            "${_extra_runtime[@]}"                           \
            > /dev/null 2>&1; then
        # Index 0 in sorted order → file_01.txt
        if diff -q "${CORPUS_DIR}/file_01.txt" "$_l4_out" > /dev/null 2>&1; then
            printf "  [✓] index 0 → file_01.txt extracted lossless OK\n"
            _pass "L4  rank_archive_extract_index  [index 0 lossless]"
        else
            printf "  [✗] extracted file does not match original\n"
            _fail "L4  rank_archive_extract_index  [content mismatch]"
        fi
    else
        printf "  [✗] extract FAILED  →  %s\n" "${LOG_DIR}/l4_D.log"
        _fail "L4  rank_archive_extract_index  [command failed]"
    fi
else
    printf "  [P] SKIPPED — L1 archive not available\n"
    SUMMARY+=("SKIP  L4  rank_archive_extract_index  [L1 failed]")
fi

# =============================================================================
#  L5. AC archive — compress dir → decompress all → lossless
# =============================================================================
echo ""
echo "───────────────────────────────────────────────────────────────"
printf "  [%s]  L5  AC archive — full roundtrip (all files)\n" "$(date '+%H:%M:%S')"
echo "───────────────────────────────────────────────────────────────"

_l5_archive="${OUT_DIR}/ac_l5.llma"
_l5_dec="${OUT_DIR}/ac_l5_dec"
rm -f "${_l5_archive}"; rm -rf "${_l5_dec}"   # no stale results from a previous run

printf "  [C] compressing corpus dir (AC) …\n"
if CUDA_VISIBLE_DEVICES="$GPU_ID" uv run src/main.py -C \
        --ac                                             \
        --base-dir     "$OUT_DIR"                        \
        --input-file   "corpus"                          \
        --model-name   "$MODEL"                          \
        --tokenizer-name "$_tok"                         \
        --dtype        "$DTYPE"                          \
        --device       "$DEVICE"                         \
        -b "$BS" -w "$WS"                                \
        --output-file  "${OUT_DIR}/ac_l5.llma"             \
        --save-results --save-results-base-dir "$RESULTS_DIR" \
        --trust-remote-code                              \
        --force-overwrite-output                         \
        --verbose 2 -l "${LOG_DIR}/l5_C.log" -f         \
        "${_extra_runtime[@]}"                           \
        > /dev/null 2>&1; then
    printf "  [C] OK   ac_l5.llma  (%d bytes)\n" "$(wc -c < "$_l5_archive")"
else
    printf "  [C] FAILED  →  %s\n" "${LOG_DIR}/l5_C.log"
    _fail "L5  ac_archive_roundtrip  [compress failed]"
    _l5_archive=""
fi

if [[ -n "${_l5_archive:-}" && -f "$_l5_archive" ]]; then
    mkdir -p "$_l5_dec"
    printf "  [D] decompressing all files (AC) …\n"
    if CUDA_VISIBLE_DEVICES="$GPU_ID" uv run src/main.py -D \
            --ac                                             \
            --base-dir     "$OUT_DIR"                        \
            --input-file   "$(basename "$_l5_archive")"      \
            --output-dir   "$_l5_dec"                        \
            --trust-remote-code                              \
            --force-overwrite-output                         \
            --verbose 2 -l "${LOG_DIR}/l5_D.log" -f         \
            "${_extra_runtime[@]}"                           \
            > /dev/null 2>&1; then
        _all_ok=true
        for _f in file_01.txt file_02.txt file_03.txt; do
            if ! diff -q "${CORPUS_DIR}/${_f}" "${_l5_dec}/${_f}" > /dev/null 2>&1; then
                printf "  [✗] MISMATCH: %s\n" "$_f"
                _all_ok=false
            fi
        done
        if $_all_ok; then
            printf "  [✓] all 3 files lossless OK\n"
            _pass "L5  ac_archive_roundtrip  [all files lossless]"
        else
            _fail "L5  ac_archive_roundtrip  [content mismatch]"
        fi
    else
        printf "  [D] FAILED  →  %s\n" "${LOG_DIR}/l5_D.log"
        _fail "L5  ac_archive_roundtrip  [decompress failed]"
    fi
fi

# =============================================================================
#  L6. AC archive — extract by name → single file lossless
# =============================================================================
echo ""
echo "───────────────────────────────────────────────────────────────"
printf "  [%s]  L6  AC archive — extract by name (file_03.txt)\n" "$(date '+%H:%M:%S')"
echo "───────────────────────────────────────────────────────────────"

if [[ -n "${_l5_archive:-}" && -f "$_l5_archive" ]]; then
    _l6_out="${OUT_DIR}/l6_extracted_file3.txt"
    rm -f "${_l6_out}"
    if CUDA_VISIBLE_DEVICES="$GPU_ID" uv run src/main.py -D \
            --ac                                             \
            --base-dir     "$OUT_DIR"                        \
            --input-file   "$(basename "$_l5_archive")"      \
            --output-dir   "$OUT_DIR"                        \
            --output-file  "l6_extracted_file3.txt"          \
            --extract-file "file_03.txt"                      \
            --trust-remote-code                              \
            --force-overwrite-output                         \
            --verbose 2 -l "${LOG_DIR}/l6_D.log" -f         \
            "${_extra_runtime[@]}"                           \
            > /dev/null 2>&1; then
        if diff -q "${CORPUS_DIR}/file_03.txt" "$_l6_out" > /dev/null 2>&1; then
            printf "  [✓] file_03.txt extracted lossless OK\n"
            _pass "L6  ac_archive_extract_name  [file_03.txt lossless]"
        else
            printf "  [✗] extracted file does not match original\n"
            _fail "L6  ac_archive_extract_name  [content mismatch]"
        fi
    else
        printf "  [✗] extract FAILED  →  %s\n" "${LOG_DIR}/l6_D.log"
        _fail "L6  ac_archive_extract_name  [command failed]"
    fi
else
    printf "  [P] SKIPPED — L5 archive not available\n"
    SUMMARY+=("SKIP  L6  ac_archive_extract_name  [L5 failed]")
fi

# =============================================================================
#  L7. Rank archive + LoRA — compress dir with --lora-train → decompress all
# =============================================================================
echo ""
echo "───────────────────────────────────────────────────────────────"
printf "  [%s]  L7  rank archive + LoRA — full roundtrip\n" "$(date '+%H:%M:%S')"
echo "───────────────────────────────────────────────────────────────"

_l7_archive="${OUT_DIR}/rank_l7_lora.llma"
_l7_dec="${OUT_DIR}/rank_l7_lora_dec"
rm -f "${_l7_archive}"; rm -rf "${_l7_dec}"   # no stale results from a previous run

printf "  [C] compressing corpus dir (rank + --lora-train) …\n"
if CUDA_VISIBLE_DEVICES="$GPU_ID" uv run src/main.py -C \
        --base-dir     "$OUT_DIR"                        \
        --input-file   "corpus"                          \
        --model-name   "$MODEL"                          \
        --tokenizer-name "$_tok"                         \
        --dtype        "$DTYPE"                          \
        --device       "$DEVICE"                         \
        -b "$BS" -w "$WS"                                \
        --output-file  "${OUT_DIR}/rank_l7_lora.llma"      \
        --lora-train                                     \
        --save-results --save-results-base-dir "$RESULTS_DIR" \
        --trust-remote-code                              \
        --force-overwrite-output                         \
        --verbose 2 -l "${LOG_DIR}/l7_C.log" -f         \
        "${_extra_runtime[@]}"                           \
        > /dev/null 2>&1; then
    printf "  [C] OK   rank_l7_lora.llma  (%d bytes)\n" "$(wc -c < "$_l7_archive")"
else
    printf "  [C] FAILED  →  %s\n" "${LOG_DIR}/l7_C.log"
    _fail "L7  rank_archive_lora_roundtrip  [compress failed]"
fi

if [[ -n "${_l7_archive:-}" && -f "$_l7_archive" ]]; then
    mkdir -p "$_l7_dec"
    printf "  [D] decompressing all files (rank + LoRA) …\n"
    if CUDA_VISIBLE_DEVICES="$GPU_ID" uv run src/main.py -D \
            --base-dir     "$OUT_DIR"                        \
            --input-file   "$(basename "$_l7_archive")"      \
            --output-dir   "$_l7_dec"                        \
            --trust-remote-code                              \
            --force-overwrite-output                         \
            --verbose 2 -l "${LOG_DIR}/l7_D.log" -f         \
            "${_extra_runtime[@]}"                           \
            > /dev/null 2>&1; then
        _all_ok=true
        for _f in file_01.txt file_02.txt file_03.txt; do
            if ! diff -q "${CORPUS_DIR}/${_f}" "${_l7_dec}/${_f}" > /dev/null 2>&1; then
                printf "  [✗] MISMATCH: %s\n" "$_f"
                _all_ok=false
            fi
        done
        if $_all_ok; then
            printf "  [✓] all 3 files lossless OK\n"
            _pass "L7  rank_archive_lora_roundtrip  [all files lossless]"
        else
            _fail "L7  rank_archive_lora_roundtrip  [content mismatch]"
        fi
    else
        printf "  [D] FAILED  →  %s\n" "${LOG_DIR}/l7_D.log"
        _fail "L7  rank_archive_lora_roundtrip  [decompress failed]"
    fi
fi

# =============================================================================
#  L8. Rank archive + KV — compress with --kv → decompress all → lossless
# =============================================================================
echo ""
echo "───────────────────────────────────────────────────────────────"
printf "  [%s]  L8  rank archive + KV — full roundtrip\n" "$(date '+%H:%M:%S')"
echo "───────────────────────────────────────────────────────────────"

_l8_archive="${OUT_DIR}/rank_l8_kv.llma"
_l8_dec="${OUT_DIR}/rank_l8_kv_dec"
rm -f "${_l8_archive}"; rm -rf "${_l8_dec}"   # no stale results from a previous run

printf "  [C] compressing corpus dir (rank + --kv) …\n"
if CUDA_VISIBLE_DEVICES="$GPU_ID" uv run src/main.py -C \
        --base-dir     "$OUT_DIR"                        \
        --input-file   "corpus"                          \
        --model-name   "$MODEL"                          \
        --tokenizer-name "$_tok"                         \
        --dtype        "$DTYPE"                          \
        --device       "$DEVICE"                         \
        -b "$BS" -w "$WS"                                \
        --output-file  "${OUT_DIR}/rank_l8_kv.llma"      \
        --kv                                             \
        --save-results --save-results-base-dir "$RESULTS_DIR" \
        --trust-remote-code                              \
        --force-overwrite-output                         \
        --verbose 2 -l "${LOG_DIR}/l8_C.log" -f         \
        "${_extra_runtime[@]}"                           \
        > /dev/null 2>&1; then
    printf "  [C] OK   rank_l8_kv.llma  (%d bytes)\n" "$(wc -c < "$_l8_archive")"
else
    printf "  [C] FAILED  →  %s\n" "${LOG_DIR}/l8_C.log"
    _fail "L8  rank_archive_kv_roundtrip  [compress failed]"
fi

if [[ -f "$_l8_archive" ]]; then
    mkdir -p "$_l8_dec"
    printf "  [D] decompressing all files (rank + KV) …\n"
    if CUDA_VISIBLE_DEVICES="$GPU_ID" uv run src/main.py -D \
            --base-dir     "$OUT_DIR"                        \
            --input-file   "$(basename "$_l8_archive")"      \
            --output-dir   "$_l8_dec"                        \
            --trust-remote-code                              \
            --force-overwrite-output                         \
            --verbose 2 -l "${LOG_DIR}/l8_D.log" -f         \
            "${_extra_runtime[@]}"                           \
            > /dev/null 2>&1; then
        _all_ok=true
        for _f in file_01.txt file_02.txt file_03.txt; do
            if ! diff -q "${CORPUS_DIR}/${_f}" "${_l8_dec}/${_f}" > /dev/null 2>&1; then
                printf "  [✗] MISMATCH: %s\n" "$_f"
                _all_ok=false
            fi
        done
        if $_all_ok; then
            printf "  [✓] all 3 files lossless OK\n"
            _pass "L8  rank_archive_kv_roundtrip  [all files lossless]"
        else
            _fail "L8  rank_archive_kv_roundtrip  [content mismatch]"
        fi
    else
        printf "  [D] FAILED  →  %s\n" "${LOG_DIR}/l8_D.log"
        _fail "L8  rank_archive_kv_roundtrip  [decompress failed]"
    fi
fi

# =============================================================================
#  L9. AC archive + KV — compress with --kv → decompress all → lossless
# =============================================================================
echo ""
echo "───────────────────────────────────────────────────────────────"
printf "  [%s]  L9  AC archive + KV — full roundtrip\n" "$(date '+%H:%M:%S')"
echo "───────────────────────────────────────────────────────────────"

_l9_archive="${OUT_DIR}/ac_l9_kv.llma"
_l9_dec="${OUT_DIR}/ac_l9_kv_dec"
rm -f "${_l9_archive}"; rm -rf "${_l9_dec}"   # no stale results from a previous run

printf "  [C] compressing corpus dir (AC + --kv) …\n"
if CUDA_VISIBLE_DEVICES="$GPU_ID" uv run src/main.py -C \
        --ac                                             \
        --base-dir     "$OUT_DIR"                        \
        --input-file   "corpus"                          \
        --model-name   "$MODEL"                          \
        --tokenizer-name "$_tok"                         \
        --dtype        "$DTYPE"                          \
        --device       "$DEVICE"                         \
        -b "$BS" -w "$WS"                                \
        --output-file  "${OUT_DIR}/ac_l9_kv.llma"        \
        --kv                                             \
        --save-results --save-results-base-dir "$RESULTS_DIR" \
        --trust-remote-code                              \
        --force-overwrite-output                         \
        --verbose 2 -l "${LOG_DIR}/l9_C.log" -f         \
        "${_extra_runtime[@]}"                           \
        > /dev/null 2>&1; then
    printf "  [C] OK   ac_l9_kv.llma  (%d bytes)\n" "$(wc -c < "$_l9_archive")"
else
    printf "  [C] FAILED  →  %s\n" "${LOG_DIR}/l9_C.log"
    _fail "L9  ac_archive_kv_roundtrip  [compress failed]"
fi

if [[ -f "$_l9_archive" ]]; then
    mkdir -p "$_l9_dec"
    printf "  [D] decompressing all files (AC + KV) …\n"
    if CUDA_VISIBLE_DEVICES="$GPU_ID" uv run src/main.py -D \
            --ac                                             \
            --base-dir     "$OUT_DIR"                        \
            --input-file   "$(basename "$_l9_archive")"      \
            --output-dir   "$_l9_dec"                        \
            --trust-remote-code                              \
            --force-overwrite-output                         \
            --verbose 2 -l "${LOG_DIR}/l9_D.log" -f         \
            "${_extra_runtime[@]}"                           \
            > /dev/null 2>&1; then
        _all_ok=true
        for _f in file_01.txt file_02.txt file_03.txt; do
            if ! diff -q "${CORPUS_DIR}/${_f}" "${_l9_dec}/${_f}" > /dev/null 2>&1; then
                printf "  [✗] MISMATCH: %s\n" "$_f"
                _all_ok=false
            fi
        done
        if $_all_ok; then
            printf "  [✓] all 3 files lossless OK\n"
            _pass "L9  ac_archive_kv_roundtrip  [all files lossless]"
        else
            _fail "L9  ac_archive_kv_roundtrip  [content mismatch]"
        fi
    else
        printf "  [D] FAILED  →  %s\n" "${LOG_DIR}/l9_D.log"
        _fail "L9  ac_archive_kv_roundtrip  [decompress failed]"
    fi
fi

# =============================================================================
#  L10. AC archive + LoRA — compress with --lora-train → decompress all → lossless
# =============================================================================
echo ""
echo "───────────────────────────────────────────────────────────────"
printf "  [%s]  L10  AC archive + LoRA — full roundtrip\n" "$(date '+%H:%M:%S')"
echo "───────────────────────────────────────────────────────────────"

_l10_archive="${OUT_DIR}/ac_l10_lora.llma"
_l10_dec="${OUT_DIR}/ac_l10_lora_dec"
rm -f "${_l10_archive}"; rm -rf "${_l10_dec}"   # no stale results from a previous run

printf "  [C] compressing corpus dir (AC + --lora-train) …\n"
if CUDA_VISIBLE_DEVICES="$GPU_ID" uv run src/main.py -C \
        --ac                                             \
        --base-dir     "$OUT_DIR"                        \
        --input-file   "corpus"                          \
        --model-name   "$MODEL"                          \
        --tokenizer-name "$_tok"                         \
        --dtype        "$DTYPE"                          \
        --device       "$DEVICE"                         \
        -b "$BS" -w "$WS"                                \
        --output-file  "${OUT_DIR}/ac_l10_lora.llma"     \
        --lora-train                                     \
        --save-results --save-results-base-dir "$RESULTS_DIR" \
        --trust-remote-code                              \
        --force-overwrite-output                         \
        --verbose 2 -l "${LOG_DIR}/l10_C.log" -f        \
        "${_extra_runtime[@]}"                           \
        > /dev/null 2>&1; then
    printf "  [C] OK   ac_l10_lora.llma  (%d bytes)\n" "$(wc -c < "$_l10_archive")"
else
    printf "  [C] FAILED  →  %s\n" "${LOG_DIR}/l10_C.log"
    _fail "L10  ac_archive_lora_roundtrip  [compress failed]"
fi

if [[ -f "$_l10_archive" ]]; then
    mkdir -p "$_l10_dec"
    printf "  [D] decompressing all files (AC + LoRA) …\n"
    if CUDA_VISIBLE_DEVICES="$GPU_ID" uv run src/main.py -D \
            --ac                                             \
            --base-dir     "$OUT_DIR"                        \
            --input-file   "$(basename "$_l10_archive")"     \
            --output-dir   "$_l10_dec"                       \
            --trust-remote-code                              \
            --force-overwrite-output                         \
            --verbose 2 -l "${LOG_DIR}/l10_D.log" -f        \
            "${_extra_runtime[@]}"                           \
            > /dev/null 2>&1; then
        _all_ok=true
        for _f in file_01.txt file_02.txt file_03.txt; do
            if ! diff -q "${CORPUS_DIR}/${_f}" "${_l10_dec}/${_f}" > /dev/null 2>&1; then
                printf "  [✗] MISMATCH: %s\n" "$_f"
                _all_ok=false
            fi
        done
        if $_all_ok; then
            printf "  [✓] all 3 files lossless OK\n"
            _pass "L10  ac_archive_lora_roundtrip  [all files lossless]"
        else
            _fail "L10  ac_archive_lora_roundtrip  [content mismatch]"
        fi
    else
        printf "  [D] FAILED  →  %s\n" "${LOG_DIR}/l10_D.log"
        _fail "L10  ac_archive_lora_roundtrip  [decompress failed]"
    fi
fi

# =============================================================================
#  L11. Rank archive cross-file batching — 10 files, batch_size=CF_BS
#       Roundtrip (all 10) + subset extraction (indices 0, 4, 9)
# =============================================================================
echo ""
echo "───────────────────────────────────────────────────────────────"
printf "  [%s]  L11  rank cross-file batching  (10 files, BS=%s)\n" "$(date '+%H:%M:%S')" "$CF_BS"
echo "───────────────────────────────────────────────────────────────"

_l11_archive="${OUT_DIR}/rank_l11_cf.llma"
_l11_dec="${OUT_DIR}/rank_l11_cf_dec"
rm -f "${_l11_archive}"; rm -rf "${_l11_dec}"   # no stale results from a previous run

printf "  [C] compressing 10-file corpus (rank, BS=%s) …\n" "$CF_BS"
if CUDA_VISIBLE_DEVICES="$GPU_ID" uv run src/main.py -C \
        --base-dir     "$OUT_DIR"                        \
        --input-file   "corpus_cf"                       \
        --model-name   "$MODEL"                          \
        --tokenizer-name "$_tok"                         \
        --dtype        "$DTYPE"                          \
        --device       "$DEVICE"                         \
        -b "$CF_BS" -w "$WS"                             \
        --output-file  "${OUT_DIR}/rank_l11_cf.llma"     \
        --save-results --save-results-base-dir "$RESULTS_DIR" \
        --trust-remote-code                              \
        --force-overwrite-output                         \
        --verbose 2 -l "${LOG_DIR}/l11_C.log" -f        \
        "${_extra_runtime[@]}"                           \
        > /dev/null 2>&1; then
    printf "  [C] OK   rank_l11_cf.llma  (%d bytes)\n" "$(wc -c < "$_l11_archive")"
else
    printf "  [C] FAILED  →  %s\n" "${LOG_DIR}/l11_C.log"
    _fail "L11  rank_cf_roundtrip  [compress failed]"
fi

if [[ -f "$_l11_archive" ]]; then
    # --- full roundtrip ---
    mkdir -p "$_l11_dec"
    printf "  [D] decompressing all 10 files …\n"
    if CUDA_VISIBLE_DEVICES="$GPU_ID" uv run src/main.py -D \
            --base-dir     "$OUT_DIR"                        \
            --input-file   "$(basename "$_l11_archive")"     \
            --output-dir   "$_l11_dec"                       \
            --trust-remote-code                              \
            --force-overwrite-output                         \
            --verbose 2 -l "${LOG_DIR}/l11_D.log" -f        \
            "${_extra_runtime[@]}"                           \
            > /dev/null 2>&1; then
        _all_ok=true
        for _i in $(seq -w 1 10); do
            _f="file_${_i}.txt"
            if ! diff -q "${CF_CORPUS_DIR}/${_f}" "${_l11_dec}/${_f}" > /dev/null 2>&1; then
                printf "  [✗] MISMATCH: %s\n" "$_f"
                _all_ok=false
            fi
        done
        if $_all_ok; then
            printf "  [✓] all 10 files lossless OK\n"
            _pass "L11  rank_cf_roundtrip  [all 10 files lossless]"
        else
            _fail "L11  rank_cf_roundtrip  [content mismatch]"
        fi
    else
        printf "  [D] FAILED  →  %s\n" "${LOG_DIR}/l11_D.log"
        _fail "L11  rank_cf_roundtrip  [decompress failed]"
    fi

    # --- subset extraction: indices 0, 4, 9 (first, middle, last) ---
    printf "  [E] extracting subset: indices 0, 4, 9 …\n"
    _subset_ok=true
    for _idx_fname in "0:file_01.txt" "4:file_05.txt" "9:file_10.txt"; do
        _idx="${_idx_fname%%:*}"
        _fname="${_idx_fname##*:}"
        _out="${OUT_DIR}/l11_extract_${_fname}"
        rm -f "${_out}"
        if CUDA_VISIBLE_DEVICES="$GPU_ID" uv run src/main.py -D \
                --base-dir     "$OUT_DIR"                        \
                --input-file   "$(basename "$_l11_archive")"     \
                --output-dir   "$OUT_DIR"                        \
                --output-file  "l11_extract_${_fname}"           \
                --extract-file "$_idx"                           \
                --trust-remote-code                              \
                --force-overwrite-output                         \
                --verbose 2 -l "${LOG_DIR}/l11_E${_idx}.log" -f \
                "${_extra_runtime[@]}"                           \
                > /dev/null 2>&1; then
            if diff -q "${CF_CORPUS_DIR}/${_fname}" "$_out" > /dev/null 2>&1; then
                printf "  [✓] idx %s → %s lossless OK\n" "$_idx" "$_fname"
            else
                printf "  [✗] MISMATCH: idx %s → %s\n" "$_idx" "$_fname"
                _subset_ok=false
            fi
        else
            printf "  [✗] extract idx %s FAILED  →  %s\n" "$_idx" "${LOG_DIR}/l11_E${_idx}.log"
            _subset_ok=false
        fi
    done
    if $_subset_ok; then
        _pass "L11  rank_cf_extract_subset  [indices 0,4,9 lossless]"
    else
        _fail "L11  rank_cf_extract_subset  [subset mismatch or error]"
    fi
fi

# =============================================================================
#  L12. AC archive cross-file batching — 10 files, batch_size=CF_BS
#       Roundtrip (all 10) + subset extraction (indices 0, 4, 9)
# =============================================================================
echo ""
echo "───────────────────────────────────────────────────────────────"
printf "  [%s]  L12  AC cross-file batching  (10 files, BS=%s)\n" "$(date '+%H:%M:%S')" "$CF_BS"
echo "───────────────────────────────────────────────────────────────"

_l12_archive="${OUT_DIR}/ac_l12_cf.llma"
_l12_dec="${OUT_DIR}/ac_l12_cf_dec"
rm -f "${_l12_archive}"; rm -rf "${_l12_dec}"   # no stale results from a previous run

printf "  [C] compressing 10-file corpus (AC, BS=%s) …\n" "$CF_BS"
if CUDA_VISIBLE_DEVICES="$GPU_ID" uv run src/main.py -C \
        --ac                                             \
        --base-dir     "$OUT_DIR"                        \
        --input-file   "corpus_cf"                       \
        --model-name   "$MODEL"                          \
        --tokenizer-name "$_tok"                         \
        --dtype        "$DTYPE"                          \
        --device       "$DEVICE"                         \
        -b "$CF_BS" -w "$WS"                             \
        --output-file  "${OUT_DIR}/ac_l12_cf.llma"       \
        --save-results --save-results-base-dir "$RESULTS_DIR" \
        --trust-remote-code                              \
        --force-overwrite-output                         \
        --verbose 2 -l "${LOG_DIR}/l12_C.log" -f        \
        "${_extra_runtime[@]}"                           \
        > /dev/null 2>&1; then
    printf "  [C] OK   ac_l12_cf.llma  (%d bytes)\n" "$(wc -c < "$_l12_archive")"
else
    printf "  [C] FAILED  →  %s\n" "${LOG_DIR}/l12_C.log"
    _fail "L12  ac_cf_roundtrip  [compress failed]"
fi

if [[ -f "$_l12_archive" ]]; then
    # --- full roundtrip ---
    mkdir -p "$_l12_dec"
    printf "  [D] decompressing all 10 files (AC) …\n"
    if CUDA_VISIBLE_DEVICES="$GPU_ID" uv run src/main.py -D \
            --ac                                             \
            --base-dir     "$OUT_DIR"                        \
            --input-file   "$(basename "$_l12_archive")"     \
            --output-dir   "$_l12_dec"                       \
            --trust-remote-code                              \
            --force-overwrite-output                         \
            --verbose 2 -l "${LOG_DIR}/l12_D.log" -f        \
            "${_extra_runtime[@]}"                           \
            > /dev/null 2>&1; then
        _all_ok=true
        for _i in $(seq -w 1 10); do
            _f="file_${_i}.txt"
            if ! diff -q "${CF_CORPUS_DIR}/${_f}" "${_l12_dec}/${_f}" > /dev/null 2>&1; then
                printf "  [✗] MISMATCH: %s\n" "$_f"
                _all_ok=false
            fi
        done
        if $_all_ok; then
            printf "  [✓] all 10 files lossless OK\n"
            _pass "L12  ac_cf_roundtrip  [all 10 files lossless]"
        else
            _fail "L12  ac_cf_roundtrip  [content mismatch]"
        fi
    else
        printf "  [D] FAILED  →  %s\n" "${LOG_DIR}/l12_D.log"
        _fail "L12  ac_cf_roundtrip  [decompress failed]"
    fi

    # --- subset extraction: indices 0, 4, 9 ---
    printf "  [E] extracting subset: indices 0, 4, 9 …\n"
    _subset_ok=true
    for _idx_fname in "0:file_01.txt" "4:file_05.txt" "9:file_10.txt"; do
        _idx="${_idx_fname%%:*}"
        _fname="${_idx_fname##*:}"
        _out="${OUT_DIR}/l12_extract_${_fname}"
        rm -f "${_out}"
        if CUDA_VISIBLE_DEVICES="$GPU_ID" uv run src/main.py -D \
                --ac                                             \
                --base-dir     "$OUT_DIR"                        \
                --input-file   "$(basename "$_l12_archive")"     \
                --output-dir   "$OUT_DIR"                        \
                --output-file  "l12_extract_${_fname}"           \
                --extract-file "$_idx"                           \
                --trust-remote-code                              \
                --force-overwrite-output                         \
                --verbose 2 -l "${LOG_DIR}/l12_E${_idx}.log" -f \
                "${_extra_runtime[@]}"                           \
                > /dev/null 2>&1; then
            if diff -q "${CF_CORPUS_DIR}/${_fname}" "$_out" > /dev/null 2>&1; then
                printf "  [✓] idx %s → %s lossless OK\n" "$_idx" "$_fname"
            else
                printf "  [✗] MISMATCH: idx %s → %s\n" "$_idx" "$_fname"
                _subset_ok=false
            fi
        else
            printf "  [✗] extract idx %s FAILED  →  %s\n" "$_idx" "${LOG_DIR}/l12_E${_idx}.log"
            _subset_ok=false
        fi
    done
    if $_subset_ok; then
        _pass "L12  ac_cf_extract_subset  [indices 0,4,9 lossless]"
    else
        _fail "L12  ac_cf_extract_subset  [subset mismatch or error]"
    fi
fi

# =============================================================================
#  Summary
# =============================================================================
_print_summary

printf "  Results CSV : %s/\n" "$RESULTS_DIR"
printf "  Logs        : %s/\n" "$LOG_DIR"
printf "  Outputs     : %s/\n" "$OUT_DIR"
echo ""

[[ "$FAIL" -gt 0 ]] && exit 1 || exit 0
