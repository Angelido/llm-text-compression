#!/usr/bin/env bash
# =============================================================================
# sanity_check.sh  —  LLM compression lossless correctness suite
# =============================================================================
#
# Runs a set of compress → decompress → diff experiments that together cover:
#   - Rank pipeline: expgolomb, varint, rle, twostream, rice, egk, zeta, dense, delta
#   - KV-cache pipeline: --kv with expgolomb, context_tokens, rice+max-rank
#   - max-rank auto: FORMAT_VERSION 12 overflow (token_id) with expgolomb, rice, zeta
#   - LoRA fine-tuning: --lora-train embedded in file, --lora-sample
#   - Dry-run: --dry-run must not create output file
#   - AC pipeline — range (GPU interval-capture): TF ×4, KV ×1, RA ×1
#   - AC pipeline — rans (CPU reference): TF ×3, KV ×1, RA ×1 + partial ×2
#   - Mask modes: mask_ratio (fractional) and context_tokens (fixed count)
#   - Outer compressors: zstd (default for varint and dense byte-level); others write .llm directly unless --compressor is specified
#
# 51 checks in total: 47 compress → decompress → byte-exact diff runs (R1–R19 and
# A1–A11, several with variants), 3 partial (random-access) decompressions (R11, A12,
# A13) and 1 --dry-run check. A non-zero exit code means at least one check failed.
#
# Usage
# -----
#   bash scripts/sanity_check.sh [options]
#   nohup bash scripts/sanity_check.sh --gpu 0 > results/logs/sanity.log 2>&1 &
#
# Options
# -------
#   --gpu      ID    CUDA device index                   (default: 0)
#   --input    FILE  input UTF-8 text file               (default: see CONFIGURE below)
#   --model    NAME  HuggingFace model ID                (default: see CONFIGURE below)
#   --dtype    T     bfloat16 | float16 | float32        (default: bfloat16)
#   -w, --window-size  N  tokens per window              (default: 256)
#   -b, --batch-size   N  windows per batch (rank only)  (default: 64)
#   --out-dir  DIR   compressed / decompressed outputs   (default: see CONFIGURE below)
#   --log-dir  DIR   per-test log directory              (default: see CONFIGURE below)
#   --results-dir DIR  CSV results directory             (default: see CONFIGURE below)
#   --stats-dir   DIR  stats output directory            (default: see CONFIGURE below)
#   --with-stats       collect --stats during compression (default: off)
#                      NOTE: stats are NOT needed for the lossless check itself.
#                      Enable only if you also want to inspect rank/AC statistics.
#   --progress         show tqdm progress bars           (default: off)
#   --stop-on-fail     exit immediately on first failure (default: off)
#
# =============================================================================

set -uo pipefail

# =============================================================================
# CONFIGURE — edit these defaults to match your environment
# =============================================================================
GPU_ID=0
INPUT="corpus/text/enwik8_1Mb"        # UTF-8 text file to compress (default: first 1 MiB of enwik8; a ~100 KB file is faster)
MODEL="meta-llama/Llama-3.2-1B"      # HuggingFace model ID or local path
TOKENIZER=""                          # tokenizer ID (empty = same as MODEL)
DTYPE="bfloat16"
DEVICE="cuda"
WS=256                                # tokens per window
BS=64                                 # windows per batch (rank pipeline only)

OUT_DIR="outputs/sanity"              # compressed + decompressed files land here
LOG_DIR="results/logs/sanity"         # one log file per test (compress + decompress)
RESULTS_DIR="results/csv/sanity"      # results.csv and timings.csv
STATS_DIR="results/stats"             # rank / AC stats JSON + TXT (only with --with-stats)
# =============================================================================

WITH_STATS=false
PROGRESS=false
STOP_ON_FAIL=false

# ── CLI parsing ───────────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpu)            GPU_ID="$2";       shift 2 ;;
        --input)          INPUT="$2";        shift 2 ;;
        --model)          MODEL="$2";        shift 2 ;;
        --tokenizer)      TOKENIZER="$2";   shift 2 ;;
        --dtype)          DTYPE="$2";        shift 2 ;;
        -w|--window-size) WS="$2";           shift 2 ;;
        -b|--batch-size)  BS="$2";           shift 2 ;;
        --out-dir)        OUT_DIR="$2";      shift 2 ;;
        --log-dir)        LOG_DIR="$2";      shift 2 ;;
        --results-dir)    RESULTS_DIR="$2";  shift 2 ;;
        --stats-dir)      STATS_DIR="$2";    shift 2 ;;
        --with-stats)     WITH_STATS=true;   shift 1 ;;
        --progress)       PROGRESS=true;     shift 1 ;;
        --stop-on-fail)   STOP_ON_FAIL=true; shift 1 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# ── Validation ────────────────────────────────────────────────────────────────
if [[ ! -f "$INPUT" ]]; then
    echo "ERROR: input file '$INPUT' not found."
    echo "  Set --input to a UTF-8 text file (~100 KB recommended),"
    echo "  or edit the CONFIGURE section at the top of this script."
    exit 1
fi

mkdir -p "$OUT_DIR" "$LOG_DIR" "$RESULTS_DIR" "$STATS_DIR"

INPUT_BYTES=$(wc -c < "$INPUT")
INPUT_BASE=$(basename "$INPUT")
INPUT_DIR=$(dirname  "$INPUT")

# ── Header ────────────────────────────────────────────────────────────────────
echo "═══════════════════════════════════════════════════════════════"
echo "  LLM Compression — Sanity Check Suite"
printf "  Input       : %s  (%s bytes)\n" "$INPUT" "$INPUT_BYTES"
printf "  Model       : %s  [%s]\n" "$MODEL" "$DTYPE"
printf "  Device      : cuda:%s   window=%s   batch=%s\n" "$GPU_ID" "$WS" "$BS"
printf "  Outputs     : %s/\n" "$OUT_DIR"
printf "  Logs        : %s/\n" "$LOG_DIR"
printf "  Results CSV : %s/\n" "$RESULTS_DIR"
$WITH_STATS && printf "  Stats       : %s/\n" "$STATS_DIR"
printf "  Start       : %s\n" "$(date '+%Y-%m-%d %H:%M:%S')"
echo "═══════════════════════════════════════════════════════════════"

PASS=0
FAIL=0
declare -a SUMMARY=()

# ── run_exp ───────────────────────────────────────────────────────────────────
# Usage: run_exp <name> <pipeline: rank|ac> [compress flags...]
#
#   <name>           identifier used for output files and logs
#   <pipeline>       "rank" or "ac" — controls the --ac flag
#   [compress flags] extra flags appended to the compression command only
#
# After compression, the actual output file is located with `find` so there
# is no hardcoded path assumption about extensions or level suffixes.
# ──────────────────────────────────────────────────────────────────────────────
run_exp() {
    local name="$1"
    local pipeline="$2"
    shift 2
    local -a c_extra=("$@")

    local log_c="${LOG_DIR}/${name}_C.log"
    local log_d="${LOG_DIR}/${name}_D.log"
    local decompressed="${OUT_DIR}/${name}_dec"

    local pipeline_flag=()
    [[ "$pipeline" == "ac" ]] && pipeline_flag=(--ac)

    echo ""
    echo "───────────────────────────────────────────────────────────────"
    printf "  [%s]  %s  [%s]\n" "$(date '+%H:%M:%S')" "$name" "$pipeline"
    echo "───────────────────────────────────────────────────────────────"

    local -a extra_runtime=()
    $WITH_STATS && extra_runtime+=(--stats --stats-dir "$STATS_DIR")
    $PROGRESS   && extra_runtime+=(--progress)
    local _tok="${TOKENIZER:-$MODEL}"

    # ── Compress ──────────────────────────────────────────────────────────────
    printf "  [C] compressing …\n"
    if CUDA_VISIBLE_DEVICES="$GPU_ID" uv run src/main.py -C \
            "${pipeline_flag[@]}"                            \
            --base-dir     "$INPUT_DIR"                      \
            --input-file   "$INPUT_BASE"                     \
            --model-name   "$MODEL"                          \
            --tokenizer-name "$_tok"                         \
            --dtype        "$DTYPE"                          \
            --device       "$DEVICE"                         \
            -b "$BS" -w "$WS"                                \
            --output-dir   "$OUT_DIR"                        \
            --output-file  "$name"                           \
            --save-results --save-results-base-dir "$RESULTS_DIR" \
            --trust-remote-code                              \
            --force-overwrite-output                         \
            --verbose 2 -l "$log_c" -f                       \
            "${extra_runtime[@]}"                            \
            "${c_extra[@]}"                                  \
            >> "$log_c" 2>&1; then

        # Locate the actual compressed file produced (any extension, no _dec suffix)
        local compressed
        compressed=$(find "$OUT_DIR" -maxdepth 1 -name "${name}.*" | head -1)
        if [[ -z "$compressed" ]]; then
            printf "  [C] FAILED  — output file not found in %s\n" "$OUT_DIR"
            FAIL=$(( FAIL + 1 ))
            SUMMARY+=("FAIL  $name  [output not found]")
            $STOP_ON_FAIL && { echo "Stopping on first failure."; exit 1; }
            return
        fi

        local csize ratio
        csize=$(wc -c < "$compressed")
        ratio=$(echo "scale=3; $INPUT_BYTES / $csize" | bc 2>/dev/null || echo "?")
        printf "  [C] OK   %s  (%s bytes  ratio %sx)\n" \
            "$(basename "$compressed")" "$csize" "$ratio"
    else
        printf "  [C] FAILED  →  %s\n" "$log_c"
        FAIL=$(( FAIL + 1 ))
        SUMMARY+=("FAIL  $name  [compress]")
        $STOP_ON_FAIL && { echo "Stopping on first failure."; exit 1; }
        return
    fi

    # ── Decompress ────────────────────────────────────────────────────────────
    printf "  [D] decompressing …\n"
    if CUDA_VISIBLE_DEVICES="$GPU_ID" uv run src/main.py -D \
            "${pipeline_flag[@]}"                            \
            --base-dir     "$OUT_DIR"                        \
            --input-file   "$(basename "$compressed")"       \
            --output-dir   "$OUT_DIR"                        \
            --output-file  "${name}_dec"                     \
            --trust-remote-code                              \
            --force-overwrite-output                         \
            --verbose 2 -l "$log_d" -f                       \
            >> "$log_d" 2>&1; then
        printf "  [D] OK   →  %s\n" "$decompressed"
    else
        printf "  [D] FAILED  →  %s\n" "$log_d"
        FAIL=$(( FAIL + 1 ))
        SUMMARY+=("FAIL  $name  [decompress]")
        $STOP_ON_FAIL && { echo "Stopping on first failure."; exit 1; }
        return
    fi

    # ── Lossless check ────────────────────────────────────────────────────────
    if diff "$INPUT" "$decompressed" > /dev/null 2>&1; then
        local csize ratio
        csize=$(wc -c < "$compressed")
        ratio=$(echo "scale=3; $INPUT_BYTES / $csize" | bc 2>/dev/null || echo "?")
        printf "  [✓] lossless OK\n"
        PASS=$(( PASS + 1 ))
        SUMMARY+=("PASS  $name  (${csize}B  ${ratio}x)")
    else
        local dfile="${LOG_DIR}/${name}_diff.txt"
        diff "$INPUT" "$decompressed" > "$dfile" 2>&1 || true
        printf "  [✗] CONTENT MISMATCH  →  %s\n" "$dfile"
        FAIL=$(( FAIL + 1 ))
        SUMMARY+=("FAIL  $name  [mismatch]")
        $STOP_ON_FAIL && { echo "Stopping on first failure."; exit 1; }
    fi
}

# =============================================================================
#  RANK PIPELINE TESTS
# =============================================================================
echo ""
echo "  ── RANK PIPELINE ─────────────────────────────────────────────"

# R1. Baseline — exp-Golomb, mask_ratio=0.95, zstd
run_exp "rank_r1_expgolomb_p95" rank \
    -p 0.95 --rank-encoding expgolomb

# R2. varint encoding
run_exp "rank_r2_varint_p95" rank \
    -p 0.95 --rank-encoding varint

# R3. RLE encoding
run_exp "rank_r3_rle_p95" rank \
    -p 0.95 --rank-encoding rle

# R4. Two-stream encoding
run_exp "rank_r4_twostream_p95" rank \
    -p 0.95 --rank-encoding twostream

# R5. Rice encoding + max-rank (required to bound unary prefix)
run_exp "rank_r5_rice_mr63" rank \
    -p 0.95 --rank-encoding rice --rice-k 1 --max-rank 63

# R5a–R5k. New encoder variants (egk, zeta, dense, delta)
run_exp "rank_r5_egk_k0_eq_expgolomb" rank \
    -p 0.95 --rank-encoding egk --eg-k 0

run_exp "rank_r5_egk_k2" rank \
    -p 0.95 --rank-encoding egk --eg-k 2

run_exp "rank_r5_egk_auto" rank \
    -p 0.95 --rank-encoding egk --eg-k auto

run_exp "rank_r5_zeta_k2" rank \
    -p 0.95 --rank-encoding zeta --zeta-k 2

run_exp "rank_r5_zeta_k3" rank \
    -p 0.95 --rank-encoding zeta --zeta-k 3

run_exp "rank_r5_zeta_auto" rank \
    -p 0.95 --rank-encoding zeta --zeta-k auto

run_exp "rank_r5_dense_s128" rank \
    -p 0.95 --rank-encoding dense --sc-s 128

run_exp "rank_r5_dense_auto" rank \
    -p 0.95 --rank-encoding dense --sc-s auto

# Dense with k<8 (bit-level alphabets)
run_exp "rank_r5_dense_k4_auto" rank \
    -p 0.95 --rank-encoding dense --sc-k 4

run_exp "rank_r5_dense_k3_s2" rank \
    -p 0.95 --rank-encoding dense --sc-k 3 --sc-s 2

run_exp "rank_r5_dense_k_auto" rank \
    -p 0.95 --rank-encoding dense --sc-k auto

run_exp "rank_r5_dense_k8_zstd" rank \
    -p 0.95 --rank-encoding dense --compressor zstd

run_exp "rank_r5_dense_k8_none" rank \
    -p 0.95 --rank-encoding dense --sc-k 8 --compressor none

run_exp "rank_r5_delta" rank \
    -p 0.95 --rank-encoding delta

run_exp "rank_r5_egk_k2_mr63" rank \
    -p 0.95 --rank-encoding egk --eg-k 2 --max-rank 63

run_exp "rank_r5_zeta_k2_ra" rank \
    -p 0.95 --rank-encoding zeta --zeta-k 2 --random-access

# R6. mask_ratio=1.0 — BOS as sole context, all tokens compressed
run_exp "rank_r6_expgolomb_p100" rank \
    -p 1.0 --rank-encoding expgolomb

# R7. context_tokens=0 — identical semantics to mask_ratio=1.0
run_exp "rank_r7_ctx0" rank \
    --context-tokens 0 --rank-encoding expgolomb

# R8. context_tokens=4 — fixed 4 verbatim context tokens per window
run_exp "rank_r8_ctx4" rank \
    --context-tokens 4 --rank-encoding expgolomb

# R9. varint + LZMA outer compressor (varint is the only encoding that uses outer compression)
run_exp "rank_r9_varint_lzma" rank \
    -p 0.95 --rank-encoding varint --compressor lzma

# Varint without outer compressor (experimental, enables random access)
run_exp "rank_r9b_varint_none_ra" rank \
    -p 0.95 --rank-encoding varint --compressor none --random-access

# expgolomb with outer compressor (non-default but valid)
run_exp "rank_r9c_expgolomb_zstd" rank \
    -p 0.95 --rank-encoding expgolomb --compressor zstd

# R10. expgolomb + --random-access (verifies seek table written and full decompression still works)
run_exp "rank_r10_expgolomb_ra" rank \
    -p 0.95 --rank-encoding expgolomb --random-access

# R11. expgolomb + --random-access + partial decompression (windows 1–3)
# This is a smoke test: compress with seek table, decompress a window range, verify no crash.
echo ""
echo "───────────────────────────────────────────────────────────────"
printf "  [%s]  rank_r11_expgolomb_ra_partial  [rank/partial]\n" "$(date '+%H:%M:%S')"
echo "───────────────────────────────────────────────────────────────"

_partial_compressed="${OUT_DIR}/rank_r10_expgolomb_ra.llm"
_partial_out="${OUT_DIR}/rank_r11_partial_dec"

if [[ -f "$_partial_compressed" ]]; then
    printf "  [P] decompressing windows 1–3 …\n"
    if CUDA_VISIBLE_DEVICES="$GPU_ID" uv run src/main.py -D \
            --base-dir     "$OUT_DIR"                        \
            --input-file   "rank_r10_expgolomb_ra.llm"      \
            --output-dir   "$OUT_DIR"                        \
            --output-file  "rank_r11_partial_dec"            \
            --window-start 1 --window-end 3                  \
            --trust-remote-code                              \
            --force-overwrite-output                         \
            --verbose 2 -l "${LOG_DIR}/rank_r11_P.log" -f   \
            > /dev/null 2>&1; then
        if [[ -f "$_partial_out" ]] && [[ -s "$_partial_out" ]]; then
            if python3 -c "
import sys
orig = open(sys.argv[1], encoding='utf-8').read()
part = open(sys.argv[2], encoding='utf-8').read()
sys.exit(0 if part in orig else 1)
" "$INPUT" "$_partial_out" 2>/dev/null; then
                printf "  [✓] partial decompression LOSSLESS  (content found in original)\n"
                PASS=$(( PASS + 1 ))
                SUMMARY+=("PASS  rank_r11_expgolomb_ra_partial  [partial decompress w1-3 lossless]")
            else
                printf "  [✗] partial content not found in original — MISMATCH\n"
                FAIL=$(( FAIL + 1 ))
                SUMMARY+=("FAIL  rank_r11_expgolomb_ra_partial  [partial content mismatch]")
            fi
        else
            printf "  [✗] partial decompression produced empty output\n"
            FAIL=$(( FAIL + 1 ))
            SUMMARY+=("FAIL  rank_r11_expgolomb_ra_partial  [empty output]")
        fi
    else
        printf "  [P] FAILED  →  %s\n" "${LOG_DIR}/rank_r11_P.log"
        FAIL=$(( FAIL + 1 ))
        SUMMARY+=("FAIL  rank_r11_expgolomb_ra_partial  [decompress failed]")
    fi
else
    printf "  [P] SKIPPED  — compressed file not found (R10 must have failed)\n"
    SUMMARY+=("SKIP  rank_r11_expgolomb_ra_partial  [R10 failed]")
fi

# =============================================================================
#  KV-CACHE PIPELINE TESTS  (--kv flag stored in header; decompress auto-selects path)
# =============================================================================
echo ""
echo "  ── KV-CACHE PIPELINE ─────────────────────────────────────────"

# R12. --kv + expgolomb + mask_ratio=1.0  (BOS prefix mode)
run_exp "rank_r12_kv_expgolomb_p100" rank \
    --kv -p 1.0 --rank-encoding expgolomb

# R13. --kv + expgolomb + context_tokens=4  (fixed visible prefix)
run_exp "rank_r13_kv_expgolomb_ctx4" rank \
    --kv --context-tokens 4 --rank-encoding expgolomb

# R14. --kv + rice + max-rank=63  (kv + overflow path)
run_exp "rank_r14_kv_rice_mr63" rank \
    --kv -p 0.95 --rank-encoding rice --rice-k 1 --max-rank 63

# =============================================================================
#  MAX-RANK AUTO TESTS
# =============================================================================
echo ""
echo "  ── MAX-RANK AUTO ─────────────────────────────────────────────"

# R15. expgolomb + --max-rank auto  (optimizer picks threshold, FORMAT_VERSION 12 overflow)
run_exp "rank_r15_expgolomb_mr_auto" rank \
    -p 0.95 --rank-encoding expgolomb --max-rank auto

# R16. rice + --max-rank auto  (rice benefits most from bounding unary prefix)
run_exp "rank_r16_rice_mr_auto" rank \
    -p 0.95 --rank-encoding rice --rice-k 1 --max-rank auto

# R17. zeta + --max-rank auto
run_exp "rank_r17_zeta_mr_auto" rank \
    -p 0.95 --rank-encoding zeta --zeta-k 2 --max-rank auto

# =============================================================================
#  LORA FINE-TUNING TESTS  (adapter embedded in file; decompress loads it automatically)
# =============================================================================
echo ""
echo "  ── LORA FINE-TUNING ──────────────────────────────────────────"

# R18. --lora-train + expgolomb + mask_ratio=1.0  (adapter trained on input, embedded)
run_exp "rank_r18_lora_expgolomb_p100" rank \
    --lora-train -p 1.0 --rank-encoding expgolomb

# R19. --lora-train + expgolomb + context_tokens=4 + --lora-sample 0.5
#      (faster training: 50% of input chars; checks lora_sample path)
run_exp "rank_r19_lora_expgolomb_ctx4_sample" rank \
    --lora-train --lora-sample 0.5 --context-tokens 4 --rank-encoding expgolomb

# =============================================================================
#  DRY-RUN CHECK  (--dry-run must not create any output file)
# =============================================================================
echo ""
echo "  ── DRY-RUN ───────────────────────────────────────────────────"
echo ""
echo "───────────────────────────────────────────────────────────────"
printf "  [%s]  rank_dry_run  [rank/dry-run]\n" "$(date '+%H:%M:%S')"
echo "───────────────────────────────────────────────────────────────"

_dry_out_pattern="${OUT_DIR}/rank_dry_run.*"
# Remove any leftover from a previous run
rm -f ${OUT_DIR}/rank_dry_run.* 2>/dev/null || true

if CUDA_VISIBLE_DEVICES="$GPU_ID" uv run src/main.py -C \
        --base-dir     "$INPUT_DIR"                       \
        --input-file   "$INPUT_BASE"                      \
        --model-name   "$MODEL"                           \
        --tokenizer-name "${TOKENIZER:-$MODEL}"           \
        --dtype        "$DTYPE"                           \
        --device       "$DEVICE"                          \
        -b "$BS" -w "$WS"                                 \
        --output-dir   "$OUT_DIR"                         \
        --output-file  "rank_dry_run"                     \
        --rank-encoding expgolomb -p 1.0                  \
        --dry-run                                         \
        --save-results --save-results-base-dir "$RESULTS_DIR" \
        --trust-remote-code                               \
        --force-overwrite-output                          \
        --verbose 2 -l "${LOG_DIR}/rank_dry_run_C.log" -f \
        > /dev/null 2>&1; then
    # Success exit code is expected; verify the file was NOT written
    if compgen -G "${OUT_DIR}/rank_dry_run.*" > /dev/null 2>&1; then
        printf "  [✗] --dry-run created output file (should not exist)\n"
        FAIL=$(( FAIL + 1 ))
        SUMMARY+=("FAIL  rank_dry_run  [output file created]")
    else
        printf "  [✓] --dry-run OK  (no output file written)\n"
        PASS=$(( PASS + 1 ))
        SUMMARY+=("PASS  rank_dry_run  [no output written]")
    fi
else
    printf "  [✗] --dry-run pipeline failed  →  %s\n" "${LOG_DIR}/rank_dry_run_C.log"
    FAIL=$(( FAIL + 1 ))
    SUMMARY+=("FAIL  rank_dry_run  [compress failed]")
fi

# =============================================================================
#  AC PIPELINE TESTS
# =============================================================================
echo ""
echo "  ── AC PIPELINE — range (GPU interval-capture on CUDA) ────────"

# A1. range TF — mask_ratio=1.0   (GPU IC main path)
run_exp "ac_a1_p100_range" ac \
    -p 1.0 --ac-coder range

# A2. range TF — mask_ratio=0.8
run_exp "ac_a2_p80_range" ac \
    -p 0.8 --ac-coder range

# A3. range TF — context_tokens=0 (identical to mask_ratio=1.0 for AC)
run_exp "ac_a3_ctx0_range" ac \
    --context-tokens 0 --ac-coder range

# A4. range TF — context_tokens=4
run_exp "ac_a4_ctx4_range" ac \
    --context-tokens 4 --ac-coder range

# A5. range KV — mask_ratio=1.0  (GPU IC + KV-cache path; -b 2 avoids OOM in KV mode)
run_exp "ac_a5_p100_range_kv" ac \
    -p 1.0 --ac-coder range --kv -b 2

# A6. range RA — mask_ratio=1.0  (GPU IC + random-access seek table)
run_exp "ac_a6_p100_range_ra" ac \
    -p 1.0 --ac-coder range --random-access

echo ""
echo "  ── AC PIPELINE — rans (CPU path, reference) ──────────────────"

# A7. rans TF — mask_ratio=1.0  (CPU reference)
run_exp "ac_a7_p100_rans" ac \
    -p 1.0 --ac-coder rans

# A8. rans TF — mask_ratio=0.8  (mirror of A2)
run_exp "ac_a8_p80_rans" ac \
    -p 0.8 --ac-coder rans

# A9. rans TF — context_tokens=4  (mirror of A4)
run_exp "ac_a9_ctx4_rans" ac \
    --context-tokens 4 --ac-coder rans

# A10. rans KV — mask_ratio=1.0  (mirror of A5)
run_exp "ac_a10_p100_rans_kv" ac \
    -p 1.0 --ac-coder rans --kv -b 2

# A11. rans RA — mask_ratio=1.0  (seek table; partial decomp tests reuse this file)
run_exp "ac_a11_p100_rans_ra" ac \
    -p 1.0 --ac-coder rans --random-access

# A12. rans RA — partial decompression windows 0–1  (seeks into A11's file)
echo ""
echo "───────────────────────────────────────────────────────────────"
printf "  [%s]  ac_a12_rans_ra_partial_w0_1  [ac/partial]\n" "$(date '+%H:%M:%S')"
echo "───────────────────────────────────────────────────────────────"

_ac_ra_file="${OUT_DIR}/ac_a11_p100_rans_ra.llmac"
_ac_p1_out="${OUT_DIR}/ac_a12_partial_dec"

if [[ -f "$_ac_ra_file" ]]; then
    printf "  [P] decompressing AC windows 0–1 …\n"
    if CUDA_VISIBLE_DEVICES="$GPU_ID" uv run src/main.py -D \
            --ac                                             \
            --base-dir     "$OUT_DIR"                        \
            --input-file   "ac_a11_p100_rans_ra.llmac"      \
            --output-dir   "$OUT_DIR"                        \
            --output-file  "ac_a12_partial_dec"              \
            --window-start 0 --window-end 1                  \
            --trust-remote-code                              \
            --force-overwrite-output                         \
            --verbose 2 -l "${LOG_DIR}/ac_a12_P.log" -f     \
            > /dev/null 2>&1; then
        if [[ -f "$_ac_p1_out" ]] && [[ -s "$_ac_p1_out" ]]; then
            if python3 -c "
import sys
orig = open(sys.argv[1], encoding='utf-8').read()
part = open(sys.argv[2], encoding='utf-8').read()
sys.exit(0 if part in orig else 1)
" "$INPUT" "$_ac_p1_out" 2>/dev/null; then
                printf "  [✓] AC partial decompression LOSSLESS  (content found in original)\n"
                PASS=$(( PASS + 1 ))
                SUMMARY+=("PASS  ac_a12_rans_ra_partial_w0_1  [partial decompress w0-1 lossless]")
            else
                printf "  [✗] AC partial content not found in original — MISMATCH\n"
                FAIL=$(( FAIL + 1 ))
                SUMMARY+=("FAIL  ac_a12_rans_ra_partial_w0_1  [partial content mismatch]")
            fi
        else
            printf "  [✗] AC partial decompression produced empty output\n"
            FAIL=$(( FAIL + 1 ))
            SUMMARY+=("FAIL  ac_a12_rans_ra_partial_w0_1  [empty output]")
        fi
    else
        printf "  [P] FAILED  →  %s\n" "${LOG_DIR}/ac_a12_P.log"
        FAIL=$(( FAIL + 1 ))
        SUMMARY+=("FAIL  ac_a12_rans_ra_partial_w0_1  [decompress failed]")
    fi
else
    printf "  [P] SKIPPED  — compressed file not found (A11 must have failed)\n"
    SUMMARY+=("SKIP  ac_a12_rans_ra_partial_w0_1  [A11 failed]")
fi

# A13. rans RA — partial decompression windows 1–3 (non-zero start, exercises seek table)
# B_real < batch_size → exercises the batch-padding fix in ac_decompress.py.
echo ""
echo "───────────────────────────────────────────────────────────────"
printf "  [%s]  ac_a13_rans_ra_partial_w1_3  [ac/partial]\n" "$(date '+%H:%M:%S')"
echo "───────────────────────────────────────────────────────────────"

_ac_p2_out="${OUT_DIR}/ac_a13_partial_dec"

if [[ -f "$_ac_ra_file" ]]; then
    printf "  [P] decompressing AC windows 1–3 …\n"
    if CUDA_VISIBLE_DEVICES="$GPU_ID" uv run src/main.py -D \
            --ac                                              \
            --base-dir     "$OUT_DIR"                         \
            --input-file   "ac_a11_p100_rans_ra.llmac"       \
            --output-dir   "$OUT_DIR"                         \
            --output-file  "ac_a13_partial_dec"               \
            --window-start 1 --window-end 3                   \
            --trust-remote-code                               \
            --force-overwrite-output                          \
            --verbose 2 -l "${LOG_DIR}/ac_a13_P.log" -f      \
            > /dev/null 2>&1; then
        if [[ -f "$_ac_p2_out" ]] && [[ -s "$_ac_p2_out" ]]; then
            if python3 -c "
import sys
orig = open(sys.argv[1], encoding='utf-8').read()
part = open(sys.argv[2], encoding='utf-8').read()
sys.exit(0 if part in orig else 1)
" "$INPUT" "$_ac_p2_out" 2>/dev/null; then
                printf "  [✓] AC partial decompression LOSSLESS  (content found in original)\n"
                PASS=$(( PASS + 1 ))
                SUMMARY+=("PASS  ac_a13_rans_ra_partial_w1_3  [partial decompress w1-3 lossless]")
            else
                printf "  [✗] AC partial content not found in original — MISMATCH\n"
                FAIL=$(( FAIL + 1 ))
                SUMMARY+=("FAIL  ac_a13_rans_ra_partial_w1_3  [partial content mismatch]")
            fi
        else
            printf "  [✗] AC partial decompression produced empty output\n"
            FAIL=$(( FAIL + 1 ))
            SUMMARY+=("FAIL  ac_a13_rans_ra_partial_w1_3  [empty output]")
        fi
    else
        printf "  [P] FAILED  →  %s\n" "${LOG_DIR}/ac_a13_P.log"
        FAIL=$(( FAIL + 1 ))
        SUMMARY+=("FAIL  ac_a13_rans_ra_partial_w1_3  [decompress failed]")
    fi
else
    printf "  [P] SKIPPED  — compressed file not found (A11 must have failed)\n"
    SUMMARY+=("SKIP  ac_a13_rans_ra_partial_w1_3  [A11 failed]")
fi

# =============================================================================
#  SUMMARY
# =============================================================================
TOTAL=$(( PASS + FAIL ))

echo ""
echo "═══════════════════════════════════════════════════════════════"
echo "  SANITY CHECK RESULTS"
echo "═══════════════════════════════════════════════════════════════"
for line in "${SUMMARY[@]}"; do
    printf "  %s\n" "$line"
done
echo "───────────────────────────────────────────────────────────────"
printf "  PASS: %d   FAIL: %d   TOTAL: %d   (%s)\n" \
    "$PASS" "$FAIL" "$TOTAL" "$(date '+%H:%M:%S')"
echo "═══════════════════════════════════════════════════════════════"
echo ""
printf "  Results CSV : %s/results.csv\n" "$RESULTS_DIR"
printf "  Logs        : %s/\n"            "$LOG_DIR"
printf "  Outputs     : %s/\n"            "$OUT_DIR"
$WITH_STATS && printf "  Stats       : %s/\n" "$STATS_DIR"
echo ""

[[ "$FAIL" -gt 0 ]] && exit 1 || exit 0
