#!/usr/bin/env bash
# =============================================================================
# roundtrip_search.sh  —  grid search with decompression + lossless check
# =============================================================================
#
# Same parameter grid as grid_search.sh, but every run is a full round trip:
#   1. compress   (main.py -C)  -> <out-dir>/<name>.llm[.<comp>]
#   2. decompress (main.py -D)  -> <out-dir>/<name>_dec
#   3. cmp <input> <name>_dec   -> byte-exact lossless check
#   4. (optional, --partial-windows "A-B C-D") decompress only those window
#      ranges and check the text is contained in the input (seek table).
#
# Results
# -------
#   <results-dir>/results.csv, timings.csv : one row for the compression and
#       one for the decompression (mode C / D), written by main.py
#       (--save-results), exactly like grid_search.sh.
#   <results-dir>/partial.csv              : one row per partial decode (range, seconds).
#   <results-dir>/roundtrip.csv            : one row per round trip, with
#       run name, flags, sizes, compression/decompression wall seconds and
#       the lossless verdict. Join key with results.csv: output_path.
#
# Extra options (on top of the grid_search.sh ones)
#   --inputs "f1 f2 ..."       run the whole grid once per input file (sequentially,
#                              each in <out-dir>/<input>_<mode>)
#   --modes "tf kv"            run once per inference mode (teacher forcing / KV cache)
#   --seek-table               pass --random-access to the compressor
#   --experiment NAME          label written to the "experiment" CSV column
#   --partial-windows "A-B C-D" also decode only windows A..B, C..D, ... after one
#                              compression (seek table; one timed row per range
#                              in partial.csv). Needs --seek-table and no outer compressor
#   --keep-dec                 keep the decompressed file (default: delete it
#                              after a successful cmp, to save disk space)
#   --stop-on-fail             stop at the first failed round trip
#   --kv                       symmetric KV-cache inference (default: teacher
#                              forcing); the mode is stored in the file header
#
# Usage
# -----
#   bash scripts/roundtrip_search.sh [options]
#   nohup bash scripts/roundtrip_search.sh --gpu 0 > results/logs/rt.log 2>&1 &
#
# ── Hardware / model ─────────────────────────────────────────────────────────
#   --gpu              ID          CUDA device index                   (default: 0)
#   --input            FILE        input UTF-8 text file
#   --model            NAME        HuggingFace model ID or local path
#   --tokenizer        NAME        tokenizer ID (empty = same as model)
#   --dtype            DTYPE       bfloat16|float16|float32            (default: bfloat16)
#   --quantization     Q           none|4bit|8bit|awq|gptq             (default: none)
#   --trust-remote-code            pass --trust-remote-code to main.py (flag)
#
# ── Pipelines ────────────────────────────────────────────────────────────────
#   --pipelines        "rank ac"   space-separated list                (default: "rank")
#
# ── Masking sweep (both pipelines) ───────────────────────────────────────────
#   --mask-ratios      "p1 p2 ..."  mask_ratio values (suffix masking)
#   --context-tokens   "n1 n2 ..."  context_tokens values
#     Both lists are swept as independent experiments.
#
# ── Rank pipeline parameters ─────────────────────────────────────────────────
#   --rank-encodings   "e1 e2 ..."  expgolomb|rice|egk|zeta|dense|varint|rle|twostream|delta|unary|gamma
#
#   Per-encoding k-parameter sweeps (each independent; only applies to its encoding):
#   --rice-ks   "k1 k2 ..."   --rice-k values (0=unary, 1,2,auto)  (default: "0")
#   --egk-ks    "k1 k2 ..."   --eg-k values   (0=expgolomb, 1,2)   (default: "0")
#   --zeta-ks   "k1 k2 ..."   --zeta-k values (>=1; 2,3 typical)   (default: "2 3")
#   --dense-ks  "k1 k2 ..."   --sc-k values   (4,6,8,auto)         (default: "8")
#     Note: dense also has --sc-s and --sc-c, but sc-s defaults to auto
#     (optimised over the rank distribution) and rarely needs manual tuning.
#
#   --max-ranks        "r1 r2 ..."  none|auto|<int>
#   --compressors      "c1 c2 ..."  none|zstd|lzma|bzip2|gzip|multi|multi-compress
#     Outer compressor is swept for EVERY rank encoding (byte-aligned or not).
#     NOTE: with "none zstd lzma" the number of runs for each encoding triples.
#   --compressor-level N            compression level (compressor default if omitted)
#   --batch-sizes      "b1 b2 ..."  windows per batch
#
# ── AC pipeline parameters ───────────────────────────────────────────────────
#   --ac-coders        "c1 c2 ..."  range|rans                         (default: "rans")
#   --ac-batch-sizes   "b1 b2 ..."  windows per batch
#   --ac-total         N            probability mass total              (default: 8388608)
#
# ── Window size (both pipelines) ─────────────────────────────────────────────
#   --window-sizes     "w1 w2 ..."  tokens per window
#
# ── LoRA sweep + config ───────────────────────────────────────────────────────
#   --loras            "none r4 r8 r16"   sweep LoRA configurations    (default: "none")
#                      "none"  → no LoRA (base model)
#                      "r{N}"  → --lora-train --lora-r N
#   --lora-epochs      N           training epochs                      (default: 1)
#   --lora-lr          F           learning rate                        (default: 5e-4)
#   --lora-targets     "q_proj,v_proj"   comma-separated target modules
#   --lora-train-file  PATH        train on external file instead of input
#   --lora-sample      N           use first N chars/fraction for training
#
# ── Model optimization ────────────────────────────────────────────────────────
#   --kv                           use symmetric KV-cache pipeline     (flag)
#   --compile                      torch.compile(reduce-overhead)      (flag)
#   --flash-attention              Flash Attention 2                   (flag)
#   --masked-tokens-block-size N   rank computation block size         (default: 512)
#
# ── Output ───────────────────────────────────────────────────────────────────
#   --out-dir          DIR         compressed file directory
#   --log-dir          DIR         per-experiment log directory
#   --results-dir      DIR         CSV results directory
#   --stats-dir        DIR         stats output directory
#   --with-stats                   save --stats for every run          (flag)
#   --progress                     show tqdm progress bars             (flag)
#
# Experiment naming convention
# ----------------------------
#   Rank: rank_w{W}_b{B}_{enc}_{mask_tag}_{mr_tag}[_k{K}][_{comp}][_lora_r{N}]
#   AC:   ac_w{W}_b{B}_{coder}_{mask_tag}[_lora_r{N}]
# =============================================================================

set -uo pipefail

# Numbers in CSV/printf must use "." as decimal separator whatever the server locale
# (with it_IT bash printf fails on "62.88" and prints "62,0").
export LC_ALL=C

# =============================================================================
# CONFIGURE — edit these defaults to match your environment and experiment goal
# =============================================================================

# ── Hardware / model ──────────────────────────────────────────────────────────
GPU_ID=0
INPUT="corpus/text/enwik8_1Mb"
MODEL="meta-llama/Llama-3.2-1B"
TOKENIZER=""                          # empty = same as MODEL
DTYPE="bfloat16"
QUANTIZATION="none"
DEVICE="cuda"
TRUST_REMOTE_CODE=false

# ── Pipeline selection ────────────────────────────────────────────────────────
PIPELINES="rank"

# ── Masking sweep (both pipelines) ────────────────────────────────────────────
MASK_RATIOS="1.0"
CONTEXT_TOKENS=""

# ── Rank pipeline parameters ──────────────────────────────────────────────────
RANK_ENCODINGS="expgolomb"

# Per-encoding k-parameter sweeps — independent lists, each applies only to its encoding.
# Theoretical sweet spots:
#   rice : k=0 (unary, best for very skewed), k=1,2 for moderate distributions
#   egk  : k=0 = expgolomb; k=1,2 shift toward larger values
#   zeta : k=1 (gamma), k=2,3 are classical (power-law α≈2 and α≈3), k=4 flatter
#   dense: k=4 (nibble), k=6, k=8 (byte-level, byte-aligned, benefits from zstd)
RICE_KS="0"
EGK_KS="0"
ZETA_KS="2 3"
DENSE_KS="8"

MAX_RANKS="none"
COMPRESSORS="none"     # swept for every rank encoding (integer coders included)
COMPRESSOR_LEVEL=""    # empty = compressor-specific default
BATCH_SIZES="64"

# ── AC pipeline parameters ────────────────────────────────────────────────────
AC_CODERS="rans"
AC_BATCH_SIZES="64"
AC_TOTAL=""            # empty = default (8388608 = 2^23)

# ── Window size (both pipelines) ──────────────────────────────────────────────
WINDOW_SIZES="256"

# ── LoRA sweep + config ───────────────────────────────────────────────────────
LORAS="none"           # "none r4 r8 r16" — "r{N}" = --lora-train --lora-r N
LORA_EPOCHS="1"          # space-separated for sweep: "1 3 5"
LORA_LR="5e-4"
LORA_TARGETS="q_proj,v_proj"
LORA_TRAIN_FILE=""     # empty = train on input text
LORA_SAMPLE=""         # empty = use full text

# ── Model optimization flags ──────────────────────────────────────────────────
USE_KV=false
USE_COMPILE=false
USE_FLASH_ATTN=false
MASKED_TOKENS_BLOCK_SIZE=""    # empty = use default (512)

# ── Output paths ──────────────────────────────────────────────────────────────
OUT_DIR="outputs/roundtrip"
LOG_DIR="results/logs/roundtrip"
RESULTS_DIR="results/csv/roundtrip"
STATS_DIR="results/stats"

# =============================================================================

WITH_STATS=false
PROGRESS=false
EXPERIMENT=""
SEEK_TABLE=false
PARTIAL_WINDOWS=""
KEEP_DEC=false
STOP_ON_FAIL=false


# ── Multi-input / multi-mode expansion ───────────────────────────────────────
# --inputs "f1 f2 ..."   run once per input file
# --modes  "tf kv"       run once per inference mode  (round-trip script only)
# The script calls ITSELF once per combination, sequentially (never in parallel,
# so timings stay clean), each in its own sub-dir <out-dir>/<input>_<mode> and
# <log-dir>/<input>_<mode>. All other options are passed through unchanged.
_expand_combos() {
    local -a pass=() a=("$@")
    local inputs="" modes="" single_in="" outd="$OUT_DIR" logd="$LOG_DIR" kvflag=false i=0
    while [[ $i -lt ${#a[@]} ]]; do
        case "${a[$i]}" in
            --inputs)  inputs="${a[$((i+1))]:-}";    i=$((i+2)) ;;
            --modes)   modes="${a[$((i+1))]:-}";     i=$((i+2)) ;;
            --input)   single_in="${a[$((i+1))]:-}"; i=$((i+2)) ;;
            --out-dir) outd="${a[$((i+1))]:-}";      i=$((i+2)) ;;
            --log-dir) logd="${a[$((i+1))]:-}";      i=$((i+2)) ;;
            --kv)      kvflag=true;                  i=$((i+1)) ;;
            *)         pass+=("${a[$i]}");           i=$((i+1)) ;;
        esac
    done
    [[ -z "$inputs" && -z "$modes" ]] && return 1          # nothing to expand
    [[ -z "$inputs" ]] && inputs="${single_in:-$INPUT}"
    if [[ -z "$modes" ]]; then $kvflag && modes="kv" || modes="tf"; fi
    local rc=0 f m tag base
    for f in $inputs; do
        for m in $modes; do
            base="$(basename "$f")"; base="${base%.txt}"
            tag="$base"; [[ "$_COMBO_USE_MODES" == true ]] && tag="${base}_${m}"
            local -a kvf=(); [[ "$m" == "kv" ]] && kvf=(--kv)
            echo ""; echo "▶ combination: input=$f mode=$m  ->  $outd/$tag"
            bash "$0" ${pass[@]+"${pass[@]}"} --input "$f" ${kvf[@]+"${kvf[@]}"} \
                --out-dir "$outd/$tag" --log-dir "$logd/$tag" || rc=1
            [[ "$_COMBO_USE_MODES" != true ]] && break      # grid: modes do not multiply runs
        done
    done
    exit $rc
}
_COMBO_USE_MODES=true
if [[ " $* " == *" --inputs "* || " $* " == *" --modes "* ]]; then _expand_combos "$@"; fi

# ── CLI parsing ───────────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case "$1" in
        # Hardware / model
        --gpu)                    GPU_ID="$2";                   shift 2 ;;
        --input)                  INPUT="$2";                    shift 2 ;;
        --model)                  MODEL="$2";                    shift 2 ;;
        --tokenizer)              TOKENIZER="$2";                shift 2 ;;
        --dtype)                  DTYPE="$2";                    shift 2 ;;
        --quantization)           QUANTIZATION="$2";             shift 2 ;;
        --trust-remote-code)      TRUST_REMOTE_CODE=true;        shift 1 ;;
        # Pipelines
        --pipelines)              PIPELINES="$2";                shift 2 ;;
        # Masking sweep
        --mask-ratios)            MASK_RATIOS="$2";              shift 2 ;;
        --context-tokens)         CONTEXT_TOKENS="$2";           shift 2 ;;
        # Rank parameters
        --rank-encodings)         RANK_ENCODINGS="$2";           shift 2 ;;
        --rice-ks)                RICE_KS="$2";                  shift 2 ;;
        --egk-ks)                 EGK_KS="$2";                   shift 2 ;;
        --zeta-ks)                ZETA_KS="$2";                  shift 2 ;;
        --dense-ks)               DENSE_KS="$2";                 shift 2 ;;
        --max-ranks)              MAX_RANKS="$2";                shift 2 ;;
        --compressors)            COMPRESSORS="$2";              shift 2 ;;
        --compressor-level)       COMPRESSOR_LEVEL="$2";         shift 2 ;;
        --batch-sizes)            BATCH_SIZES="$2";              shift 2 ;;
        # AC parameters
        --ac-coders)              AC_CODERS="$2";                shift 2 ;;
        --ac-batch-sizes)         AC_BATCH_SIZES="$2";           shift 2 ;;
        --ac-total)               AC_TOTAL="$2";                 shift 2 ;;
        # Window size
        --window-sizes)           WINDOW_SIZES="$2";             shift 2 ;;
        # LoRA
        --loras)                  LORAS="$2";                    shift 2 ;;
        --lora-epochs)            LORA_EPOCHS="$2";              shift 2 ;;
        --lora-lr)                LORA_LR="$2";                  shift 2 ;;
        --lora-targets)           LORA_TARGETS="$2";             shift 2 ;;
        --lora-train-file)        LORA_TRAIN_FILE="$2";          shift 2 ;;
        --lora-sample)            LORA_SAMPLE="$2";              shift 2 ;;
        # Model optimization
        --kv)                     USE_KV=true;                   shift 1 ;;
        --compile)                USE_COMPILE=true;              shift 1 ;;
        --flash-attention)        USE_FLASH_ATTN=true;           shift 1 ;;
        --masked-tokens-block-size) MASKED_TOKENS_BLOCK_SIZE="$2"; shift 2 ;;
        # Output
        --out-dir)                OUT_DIR="$2";                  shift 2 ;;
        --log-dir)                LOG_DIR="$2";                  shift 2 ;;
        --results-dir)            RESULTS_DIR="$2";              shift 2 ;;
        --stats-dir)              STATS_DIR="$2";                shift 2 ;;
        --with-stats)             WITH_STATS=true;               shift 1 ;;
        --progress)               PROGRESS=true;                 shift 1 ;;
        --experiment)             EXPERIMENT="$2";               shift 2 ;;
        --seek-table)             SEEK_TABLE=true;               shift 1 ;;
        --partial-windows)        PARTIAL_WINDOWS="$2";          shift 2 ;;
        --keep-dec)               KEEP_DEC=true;                 shift 1 ;;
        --stop-on-fail)           STOP_ON_FAIL=true;             shift 1 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# ── Validation ────────────────────────────────────────────────────────────────
if [[ ! -f "$INPUT" ]]; then
    echo "ERROR: input file '$INPUT' not found."
    exit 1
fi

# Partial decoding reads windows through the seek table of a bare .llm / .llmac file:
# fail now instead of after a full compress + decompress.
if [[ -n "$PARTIAL_WINDOWS" ]]; then
    if ! $SEEK_TABLE; then
        echo "ERROR: --partial-windows needs --seek-table."
        exit 1
    fi
    if [[ " $PIPELINES " == *" rank "* ]]; then
        for c in $COMPRESSORS; do
            if [[ "$c" != "none" ]]; then
                echo "ERROR: --partial-windows needs no outer compressor (--compressors none), got '$c'."
                exit 1
            fi
        done
    fi
fi

mkdir -p "$OUT_DIR" "$LOG_DIR" "$RESULTS_DIR" "$STATS_DIR"

RT_CSV="${RESULTS_DIR}/roundtrip.csv"
if [[ ! -f "$RT_CSV" ]]; then
    echo "timestamp,run_name,pipeline,input_file,model,kv,seek_table,flags,input_bytes,compressed_bytes,ratio,compress_seconds,decompress_seconds,partial_windows,partial_ok,lossless,status,output_path" > "$RT_CSV"
fi
PART_CSV="${RESULTS_DIR}/partial.csv"
if [[ ! -f "$PART_CSV" ]]; then
    echo "timestamp,run_name,windows,seconds,status,output_path" > "$PART_CSV"
fi

INPUT_BYTES=$(wc -c < "$INPUT")
INPUT_BASE=$(basename "$INPUT")
INPUT_DIR=$(dirname  "$INPUT")
_TOK="${TOKENIZER:-$MODEL}"

# ── Build masking-spec list ───────────────────────────────────────────────────
MASKING_SPECS=""
for r in $MASK_RATIOS;     do MASKING_SPECS="${MASKING_SPECS} p:${r}";  done
for ct in $CONTEXT_TOKENS; do MASKING_SPECS="${MASKING_SPECS} ct:${ct}"; done
MASKING_SPECS="${MASKING_SPECS# }"

# ── Array parsing ─────────────────────────────────────────────────────────────
read -ra PIPELINE_LIST   <<< "$PIPELINES"
read -ra RE_LIST         <<< "$RANK_ENCODINGS"
read -ra MR_LIST         <<< "$MAX_RANKS"
read -ra MASK_LIST       <<< "$MASKING_SPECS"
read -ra CO_LIST         <<< "$COMPRESSORS"
read -ra WS_LIST         <<< "$WINDOW_SIZES"
read -ra BS_LIST         <<< "$BATCH_SIZES"
read -ra AC_CODER_LIST   <<< "$AC_CODERS"
read -ra AC_BS_LIST      <<< "$AC_BATCH_SIZES"
read -ra LORA_LIST        <<< "$LORAS"
read -ra LORA_EPOCHS_LIST <<< "$LORA_EPOCHS"
read -ra RICE_K_LIST     <<< "$RICE_KS"
read -ra EGK_K_LIST      <<< "$EGK_KS"
read -ra ZETA_K_LIST     <<< "$ZETA_KS"
read -ra DENSE_K_LIST    <<< "$DENSE_KS"

# Returns the k-list array name for an encoding (used in eval below).
# Encodings without a k-parameter return the sentinel "default".
enc_k_list_for() {
    case "$1" in
        rice)  printf '%s\n' "${RICE_KS}"  ;;
        egk)   printf '%s\n' "${EGK_KS}"   ;;
        zeta)  printf '%s\n' "${ZETA_KS}"  ;;
        dense) printf '%s\n' "${DENSE_KS}" ;;
        *)     echo "default" ;;
    esac
}

# ── Total experiment count ────────────────────────────────────────────────────
N_MASKS=${#MASK_LIST[@]}
N_LORAS=${#LORA_LIST[@]}
TOTAL=0
for pipeline in "${PIPELINE_LIST[@]}"; do
    if [[ "$pipeline" == "rank" ]]; then
        N_RE_EFF=0
        for re in "${RE_LIST[@]}"; do
            # Build the k-list for this encoding
            local_ks=()
            read -ra local_ks <<< "$(enc_k_list_for "$re")"
            for kval in "${local_ks[@]}"; do
                N_RE_EFF=$(( N_RE_EFF + ${#CO_LIST[@]} ))
            done
        done
        TOTAL=$(( TOTAL + N_RE_EFF * ${#MR_LIST[@]} * N_MASKS * ${#WS_LIST[@]} * ${#BS_LIST[@]} * N_LORAS * ${#LORA_EPOCHS_LIST[@]} ))
    elif [[ "$pipeline" == "ac" ]]; then
        TOTAL=$(( TOTAL + N_MASKS * ${#WS_LIST[@]} * ${#AC_BS_LIST[@]} * ${#AC_CODER_LIST[@]} * N_LORAS * ${#LORA_EPOCHS_LIST[@]} ))
    fi
done

# ── Header ────────────────────────────────────────────────────────────────────
echo "═══════════════════════════════════════════════════════════════"
echo "  LLM Compression Round-Trip Search"
printf "  Input      : %s  (%s bytes)\n" "$INPUT" "$INPUT_BYTES"
printf "  Model      : %s\n" "$MODEL"
printf "  Tokenizer  : %s\n" "${TOKENIZER:-"(same as model)"}"
printf "  dtype=%-10s  quant=%-8s  device=%s:%s\n" "$DTYPE" "$QUANTIZATION" "$DEVICE" "$GPU_ID"
printf "  KV=%-5s  compile=%-5s  flash_attn=%-5s\n" "$USE_KV" "$USE_COMPILE" "$USE_FLASH_ATTN"
printf "  Pipelines  : [%s]\n" "$PIPELINES"
printf "  Masking    : [%s]\n" "$MASKING_SPECS"
printf "  LoRA       : [%s]  epochs=[%s]  lr=%s  targets=%s\n" "$LORAS" "$LORA_EPOCHS" "$LORA_LR" "$LORA_TARGETS"
if [[ "$PIPELINES" == *rank* ]]; then
    printf "  (rank) enc : [%s]\n" "$RANK_ENCODINGS"
    printf "  (rank) rice-ks : [%s]\n" "$RICE_KS"
    printf "  (rank) egk-ks  : [%s]\n" "$EGK_KS"
    printf "  (rank) zeta-ks : [%s]\n" "$ZETA_KS"
    printf "  (rank) dense-ks: [%s]\n" "$DENSE_KS"
    printf "  (rank) maxr: [%s]\n" "$MAX_RANKS"
    printf "  (rank) comp: [%s]  level=%s\n" "$COMPRESSORS" "${COMPRESSOR_LEVEL:-"(default)"}"
    printf "  (rank) bs  : [%s]\n" "$BATCH_SIZES"
fi
if [[ "$PIPELINES" == *ac* ]]; then
    printf "  (ac)  coder: [%s]\n" "$AC_CODERS"
    printf "  (ac)   bs  : [%s]\n" "$AC_BATCH_SIZES"
    [[ -n "$AC_TOTAL" ]] && printf "  (ac)  total: %s\n" "$AC_TOTAL"
fi
printf "  window_sz  : [%s]\n" "$WINDOW_SIZES"
printf "  Seek table : %s   partial=%s   KV=%s\n" "$SEEK_TABLE" "${PARTIAL_WINDOWS:-none}" "$USE_KV"
printf "  Total      : %d round trips\n" "$TOTAL"
printf "  Start      : %s\n" "$(date '+%Y-%m-%d %H:%M:%S')"
echo "═══════════════════════════════════════════════════════════════"

PASS=0
FAIL=0
EXP_NUM=0
declare -a SUMMARY=()

# =============================================================================
#  Helpers
# =============================================================================

mask_tag() {
    local kind="${1%%:*}" val="${1##*:}"
    [[ "$kind" == "p" ]] && echo "p${val//./}" || echo "ct${val}"
}

mask_flags() {
    local kind="${1%%:*}" val="${1##*:}"
    [[ "$kind" == "p" ]] && echo "--mask-ratio ${val}" || echo "--context-tokens ${val}"
}

mr_tag() {
    case "$1" in none) echo "nomr" ;; auto) echo "auto" ;; *) echo "mr${1}" ;; esac
}

lora_tag() { [[ "$1" == "none" ]] && echo "" || echo "_lora_${1}"; }

# enc_param_flag: (encoding, kval) → CLI flag string, or empty for "default"/no-param encodings
enc_param_flag() {
    local re="$1" kval="$2"
    [[ "$kval" == "default" ]] && return
    case "$re" in
        rice)  echo "--rice-k ${kval}"  ;;
        egk)   echo "--eg-k ${kval}"   ;;
        zeta)  echo "--zeta-k ${kval}" ;;
        dense) echo "--sc-k ${kval}"   ;;
    esac
}

# enc_param_tag: (encoding, kval) → "_k{N}" suffix, or "" for "default"/no-param encodings
enc_param_tag() {
    local kval="$2"
    [[ "$kval" == "default" ]] && echo "" || echo "_k${kval}"
}

# ── Single round trip ─────────────────────────────────────────────────────────
now_s() { date +%s.%N; }
elapsed() { awk -v a="$1" -v b="$2" 'BEGIN{printf "%.3f", b-a}'; }

run_one() {
    local name="$1" pipeline="$2"
    shift 2
    local -a extra=("$@")

    EXP_NUM=$(( EXP_NUM + 1 ))
    local log_c="${LOG_DIR}/${name}_C.log"
    local log_d="${LOG_DIR}/${name}_D.log"
    local log_p="${LOG_DIR}/${name}_P.log"
    local dec="${OUT_DIR}/${name}_dec"

    echo ""
    echo "───────────────────────────────────────────────────────────────"
    printf "  [%d/%d]  %s  [%s]  (%s)\n" \
        "$EXP_NUM" "$TOTAL" "$name" "$pipeline" "$(date '+%H:%M:%S')"
    echo "───────────────────────────────────────────────────────────────"

    local -a pipeline_flag=()
    [[ "$pipeline" == "ac" ]] && pipeline_flag=(--ac)

    local -a extra_flags=()
    $PROGRESS   && extra_flags+=(--progress)
    $WITH_STATS && extra_flags+=(--stats --stats-dir "$STATS_DIR")

    local -a quant_flags=()
    [[ "$QUANTIZATION" != "none" ]] && quant_flags+=(--quantization "$QUANTIZATION")

    local -a model_opt_flags=()
    $TRUST_REMOTE_CODE && model_opt_flags+=(--trust-remote-code)
    $USE_KV            && model_opt_flags+=(--kv)
    $USE_COMPILE       && model_opt_flags+=(--compile)
    $USE_FLASH_ATTN    && model_opt_flags+=(--flash-attention)
    $SEEK_TABLE        && model_opt_flags+=(--random-access)
    [[ -n "$MASKED_TOKENS_BLOCK_SIZE" ]] && model_opt_flags+=(--masked-tokens-block-size "$MASKED_TOKENS_BLOCK_SIZE")
    [[ -n "$COMPRESSOR_LEVEL" ]]         && model_opt_flags+=(--level "$COMPRESSOR_LEVEL")
    [[ -n "$AC_TOTAL" ]]                 && model_opt_flags+=(--ac-total "$AC_TOTAL")
    [[ -n "$EXPERIMENT" ]]               && model_opt_flags+=(--experiment "$EXPERIMENT")

    local -a model_opt_flags_d=()
    $TRUST_REMOTE_CODE && model_opt_flags_d+=(--trust-remote-code)

    local status="ok" lossless="NA" csize="" ratio="" tc="" td="" tp="" pok="NA"
    local compressed="${OUT_DIR}/${name}.llm"
    rm -f "${OUT_DIR}/${name}.llm"* "$dec"

    # ── Compress ──────────────────────────────────────────────────────────────
    local t0 t1
    t0=$(now_s)
    if CUDA_VISIBLE_DEVICES="$GPU_ID" uv run src/main.py -C \
            "${pipeline_flag[@]}"                                \
            --base-dir       "$INPUT_DIR"                        \
            --input-file     "$INPUT_BASE"                       \
            --model-name     "$MODEL"                            \
            --tokenizer-name "$_TOK"                             \
            --dtype          "$DTYPE"                            \
            --device         "$DEVICE"                           \
            --output-dir     "$OUT_DIR"                          \
            --output-file    "${name}.llm"                       \
            --save-results   --save-results-base-dir "$RESULTS_DIR" \
            --force-overwrite-output                             \
            --verbose 2 -l "$log_c" -f                           \
            "${quant_flags[@]}"                                  \
            "${model_opt_flags[@]}"                              \
            "${extra_flags[@]}"                                  \
            "${extra[@]}"                                        \
            > /dev/null 2>&1; then
        t1=$(now_s); tc=$(elapsed "$t0" "$t1")
        if [[ ! -f "$compressed" ]]; then
            compressed=$(ls "${OUT_DIR}/${name}.llm"* 2>/dev/null | head -1)
        fi
        if [[ -z "$compressed" || ! -f "$compressed" ]]; then
            status="compress_no_output"
        else
            csize=$(wc -c < "$compressed")
            ratio=$(awk -v i="$INPUT_BYTES" -v c="$csize" 'BEGIN{printf "%.4f", i/c}' 2>/dev/null)
            printf "  [C] OK   %s bytes  ratio %sx  (%.1fs)\n" "$csize" "$ratio" "$tc"
        fi
    else
        status="compress_failed"
        printf "  [C] FAILED  →  %s\n" "$log_c"
    fi

    # ── Decompress + lossless check ───────────────────────────────────────────
    if [[ "$status" == "ok" ]]; then
        t0=$(now_s)
        if CUDA_VISIBLE_DEVICES="$GPU_ID" uv run src/main.py -D \
                "${pipeline_flag[@]}"                            \
                --base-dir     "$OUT_DIR"                        \
                --input-file   "$(basename "$compressed")"       \
                --output-dir   "$OUT_DIR"                        \
                --output-file  "${name}_dec"                     \
                --save-results --save-results-base-dir "$RESULTS_DIR" \
                "${model_opt_flags_d[@]}"                        \
                --force-overwrite-output                         \
                --verbose 2 -l "$log_d" -f                       \
                > /dev/null 2>&1; then
            t1=$(now_s); td=$(elapsed "$t0" "$t1")
            if cmp -s "$INPUT" "$dec"; then
                lossless="yes"
                printf "  [D] OK   lossless  (%.1fs)\n" "$td"
            else
                lossless="NO"; status="mismatch"
                printf "  [D] MISMATCH — decompressed file differs from input\n"
            fi
        else
            status="decompress_failed"
            printf "  [D] FAILED  →  %s\n" "$log_d"
        fi
    fi

    # ── Optional partial decompression (seek table) ───────────────────────────
    # --partial-windows accepts several ranges, e.g. "0-0 100-109 500-599".
    # The file is compressed once; each range is decoded separately and timed
    # (one row per range in partial.csv).
    if [[ "$status" == "ok" && -n "$PARTIAL_WINDOWS" ]]; then
        pok="yes"
        local rng
        for rng in $PARTIAL_WINDOWS; do
            local wa="${rng%%-*}" wb="${rng##*-}"
            local part="${OUT_DIR}/${name}_partial"
            local pstat="ok"
            rm -f "$part"
            t0=$(now_s)
            if CUDA_VISIBLE_DEVICES="$GPU_ID" uv run src/main.py -D \
                    "${pipeline_flag[@]}"                            \
                    --base-dir     "$OUT_DIR"                        \
                    --input-file   "$(basename "$compressed")"       \
                    --output-dir   "$OUT_DIR"                        \
                    --output-file  "${name}_partial"                 \
                    --window-start "$wa" --window-end "$wb"          \
                    --save-results --save-results-base-dir "$RESULTS_DIR" \
                    --force-overwrite-output                         \
                    --verbose 2 -l "${log_p%.log}_${wa}-${wb}.log" -f                       \
                    > /dev/null 2>&1; then
                t1=$(now_s); tp=$(elapsed "$t0" "$t1")
                if python3 -c "
import sys
orig = open(sys.argv[1], encoding='utf-8').read()
part = open(sys.argv[2], encoding='utf-8').read()
sys.exit(0 if (part and part in orig) else 1)
" "$INPUT" "$part" 2>/dev/null; then
                    printf "  [P] OK   windows %s  (%.1fs)\n" "$rng" "$tp"
                else
                    pstat="mismatch"; pok="NO"; status="partial_mismatch"
                    printf "  [P] MISMATCH on windows %s\n" "$rng"
                fi
            else
                tp=""; pstat="failed"; pok="NO"; status="partial_failed"
                printf "  [P] FAILED windows %s →  %s\n" "$rng" "${log_p%.log}_${wa}-${wb}.log"
            fi
            printf '%s,%s,%s,%s,%s,%s\n' "$(date '+%Y-%m-%dT%H:%M:%S')" "$name" "$rng" \
                "$tp" "$pstat" "$compressed" >> "${RESULTS_DIR}/partial.csv"
            rm -f "$part"
        done
    fi

    # Free disk: the decompressed copy is only needed for the cmp above.
    if ! $KEEP_DEC && [[ "$lossless" == "yes" ]]; then rm -f "$dec"; fi

    # ── CSV row ───────────────────────────────────────────────────────────────
    printf '%s,%s,%s,%s,%s,%s,%s,"%s",%s,%s,%s,%s,%s,"%s",%s,%s,%s,%s\n' \
        "$(date '+%Y-%m-%dT%H:%M:%S')" "$name" "$pipeline" "$INPUT_BASE" "$MODEL" \
        "$USE_KV" "$SEEK_TABLE" "${extra[*]}" "$INPUT_BYTES" "$csize" "$ratio" \
        "$tc" "$td" "${PARTIAL_WINDOWS}" "$pok" "$lossless" "$status" \
        "$compressed" >> "$RT_CSV"

    if [[ "$status" == "ok" ]]; then
        PASS=$(( PASS + 1 ))
        SUMMARY+=("OK    [$EXP_NUM/$TOTAL]  $name  ${csize}B  ${ratio}x  C=${tc}s D=${td}s")
    else
        FAIL=$(( FAIL + 1 ))
        SUMMARY+=("FAIL  [$EXP_NUM/$TOTAL]  $name  ($status)")
        $STOP_ON_FAIL && { echo "Stopping on first failure."; exit 1; }
    fi
}

# =============================================================================
#  GRID LOOP
# =============================================================================
for pipeline in "${PIPELINE_LIST[@]}"; do

    # ── Rank pipeline ─────────────────────────────────────────────────────────
    if [[ "$pipeline" == "rank" ]]; then
        echo ""
        echo "  ── RANK PIPELINE ─────────────────────────────────────────────"

        for ws in "${WS_LIST[@]}"; do
          for bs in "${BS_LIST[@]}"; do
            for re in "${RE_LIST[@]}"; do

              # Build the k-list for this specific encoding.
              local_ks=()
              read -ra local_ks <<< "$(enc_k_list_for "$re")"

              for mr in "${MR_LIST[@]}"; do
                for mask_spec in "${MASK_LIST[@]}"; do
                  for kval in "${local_ks[@]}"; do
                    for co in "${CO_LIST[@]}"; do

                      for lora in "${LORA_LIST[@]}"; do
                        for epoch in "${LORA_EPOCHS_LIST[@]}"; do

                        mtag=$(mask_tag "$mask_spec")
                        mrtag=$(mr_tag  "$mr")
                        eptag=$(enc_param_tag "$re" "$kval")
                        ltag=$(lora_tag  "$lora")
                        # epoch tag: only when sweeping multiple values
                        if [[ "$lora" != "none" && ${#LORA_EPOCHS_LIST[@]} -gt 1 ]]; then
                            epo_tag="_e${epoch}"
                        else
                            epo_tag=""
                        fi

                        # Compressor tag (any encoding).
                        if [[ "$co" != "none" ]]; then
                            co_tag="_${co}"
                        else
                            co_tag=""
                        fi

                        name="rank_w${ws}_b${bs}_${re}_${mtag}_${mrtag}${eptag}${co_tag}${ltag}${epo_tag}"

                        local_extra=(-b "$bs" -w "$ws" --rank-encoding "$re")

                        [[ "$mr" != "none" ]] && local_extra+=(--max-rank "$mr")

                        read -ra mf <<< "$(mask_flags "$mask_spec")"
                        local_extra+=("${mf[@]}")

                        # Encoding k-parameter flag
                        ep_flag="$(enc_param_flag "$re" "$kval")"
                        if [[ -n "$ep_flag" ]]; then
                            read -ra epf <<< "$ep_flag"
                            local_extra+=("${epf[@]}")
                        fi

                        # Outer compressor
                        if [[ "$co" == "multi" || "$co" == "multi-compress" ]]; then
                            local_extra+=(--multi-compress)
                        elif [[ "$co" != "none" ]]; then
                            local_extra+=(--compressor "$co")
                        else
                            # explicit: otherwise varint/dense k=8 default to zstd
                            local_extra+=(--compressor none)
                        fi

                        # LoRA
                        if [[ "$lora" != "none" ]]; then
                            local_extra+=(
                                --lora-train
                                --lora-r "${lora#r}"
                                --lora-epochs "$epoch"
                                --lora-lr "$LORA_LR"
                                --lora-targets "$LORA_TARGETS"
                            )
                            [[ -n "$LORA_TRAIN_FILE" ]] && local_extra+=(--lora-train-file "$LORA_TRAIN_FILE")
                            [[ -n "$LORA_SAMPLE" ]]     && local_extra+=(--lora-sample "$LORA_SAMPLE")
                        fi

                        run_one "$name" "rank" "${local_extra[@]}"

                        done  # epoch
                      done  # lora
                    done    # co
                  done      # kval
                done        # mask_spec
              done          # mr
            done            # re
          done              # bs
        done                # ws

    # ── AC pipeline ───────────────────────────────────────────────────────────
    elif [[ "$pipeline" == "ac" ]]; then
        echo ""
        echo "  ── AC PIPELINE ───────────────────────────────────────────────"

        for ws in "${WS_LIST[@]}"; do
          for ac_bs in "${AC_BS_LIST[@]}"; do
            for coder in "${AC_CODER_LIST[@]}"; do
              for mask_spec in "${MASK_LIST[@]}"; do
                for lora in "${LORA_LIST[@]}"; do
                  for epoch in "${LORA_EPOCHS_LIST[@]}"; do

                  mtag=$(mask_tag "$mask_spec")
                  ltag=$(lora_tag "$lora")
                  if [[ "$lora" != "none" && ${#LORA_EPOCHS_LIST[@]} -gt 1 ]]; then
                      epo_tag="_e${epoch}"
                  else
                      epo_tag=""
                  fi
                  name="ac_w${ws}_b${ac_bs}_${coder}_${mtag}${ltag}${epo_tag}"

                  local_extra=(-w "$ws" --batch-size "$ac_bs" --ac-coder "$coder")

                  read -ra mf <<< "$(mask_flags "$mask_spec")"
                  local_extra+=("${mf[@]}")

                  if [[ "$lora" != "none" ]]; then
                      local_extra+=(
                          --lora-train
                          --lora-r "${lora#r}"
                          --lora-epochs "$epoch"
                          --lora-lr "$LORA_LR"
                          --lora-targets "$LORA_TARGETS"
                      )
                      [[ -n "$LORA_TRAIN_FILE" ]] && local_extra+=(--lora-train-file "$LORA_TRAIN_FILE")
                      [[ -n "$LORA_SAMPLE" ]]     && local_extra+=(--lora-sample "$LORA_SAMPLE")
                  fi

                  run_one "$name" "ac" "${local_extra[@]}"

                  done  # epoch
                done  # lora
              done    # mask_spec
            done      # coder
          done        # ac_bs
        done          # ws

    else
        echo "WARNING: unknown pipeline '$pipeline', skipping."
    fi

done

# =============================================================================
#  SUMMARY
# =============================================================================
echo ""
echo "═══════════════════════════════════════════════════════════════"
echo "  ROUND-TRIP RESULTS"
echo "═══════════════════════════════════════════════════════════════"
for line in "${SUMMARY[@]}"; do
    printf "  %s\n" "$line"
done
echo "───────────────────────────────────────────────────────────────"
printf "  OK: %d   FAIL: %d   TOTAL: %d   (%s)\n" \
    "$PASS" "$FAIL" "$TOTAL" "$(date '+%H:%M:%S')"
echo "═══════════════════════════════════════════════════════════════"
echo ""
printf "  Results : %s/  (roundtrip.csv, results.csv, timings.csv)\n"  "$RESULTS_DIR"
printf "  Outputs : %s/\n"  "$OUT_DIR"
printf "  Logs    : %s/\n"  "$LOG_DIR"
$WITH_STATS && printf "  Stats   : %s/\n" "$STATS_DIR"
echo ""

[[ "$FAIL" -gt 0 ]] && exit 1 || exit 0
