#!/usr/bin/env bash
# =============================================================================
# experiments_env.sh -- shared environment and helpers for the experiment scripts
# =============================================================================
#
# What it does
#   * Defines variables that point to the datasets and the models used in the paper.
#   * Defines where run outputs (compressed files, logs) are written.
#   * Defines three shell helpers (rt, gs, bgrun) that wrap roundtrip_search.sh and
#     grid_search.sh so that every run gets its own output/log directory.
#
# Usage (from the repository root)
#   source scripts/experiments_env.sh
#   GPU=0
#   gs "$GPU" my_experiment tag1 "$E10" --model "$M1B" --pipelines rank --window-sizes 1024
#   rt "$GPU" my_experiment tag1 "$E10" --model "$M1B" --pipelines rank --window-sizes 1024
#
# Variables you may override before sourcing (all optional)
#   DATA   Root of the datasets. Default: <repo>/corpus, the layout produced by the
#          instructions in corpus/README.md (corpus/text, corpus/code, corpus/structured).
#   BASE   Where logs/ of the runs are written. Default: <repo>/results (ignored by git).
#   OUTPUTS  Where compressed/decompressed files are written. Default: <repo>/outputs
#          (ignored by git, same default as src/main.py). Files can be large, so point it
#          to a disk with free space.
#
# Dataset variables (c = chunk size is NOT set here, only the input files)
#   E1  E10  E100   enwik8 text:          1 MiB / 10 MiB / 100 MB
#   C1  C10  C100   source code:          1 MB  / 10 MB  / 100 MB
#   S1  S10  S100   structured data:      1 MB  / 10 MB  / 100 MB
#   (the 100 MB code/structured files exist only if the corpus was built with --full)
#
# Model variables (Hugging Face IDs; gated models need `hf auth login`)
#   M1B  M3B  M8B   Llama-3.2-1B / Llama-3.2-3B / Llama-3.1-8B
#
# Helpers
#   rt <gpu> <experiment> <tag> <input> [roundtrip_search.sh options...]
#       compress + decompress + verify. Writes to
#       $OUTPUTS/<experiment>/<tag>  and  $BASE/logs/<experiment>/<tag>;
#       result CSVs go to results/csv/roundtrip (shared by all runs).
#   gs <gpu> <experiment> <tag> <input> [grid_search.sh options...]
#       compression only. Same layout; result CSVs go to results/csv/grid_search.
#   bgrun <log-name> '<commands>'
#       runs the commands in a fresh shell (environment sourced, same $GPU) under
#       nohup; output goes to results/logs/<log-name>.log. Use single quotes so that
#       variables such as $E10 are expanded by the inner shell.
#
# Each run has its own output and log directory, so several runs can proceed in
# parallel (one per GPU) without overwriting each other's files.
# =============================================================================

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

DATA="${DATA:-$REPO/corpus}"
export BASE="${BASE:-$REPO/results}"
export OUTPUTS="${OUTPUTS:-$REPO/outputs}"

export E1="$DATA/text/enwik8_1Mb"   E10="$DATA/text/enwik8_10Mb"   E100="$DATA/text/enwik8"
export C1="$DATA/code/concat/source_code_mixed_1Mb.txt"
export C10="$DATA/code/concat/source_code_mixed.txt"
export C100="$DATA/code/concat/source_code_mixed_100Mb.txt"
export S1="$DATA/structured/concat/structured_data_mixed_1Mb.txt"
export S10="$DATA/structured/concat/structured_data_mixed.txt"
export S100="$DATA/structured/concat/structured_data_mixed_100Mb.txt"

export M1B="meta-llama/Llama-3.2-1B"
export M3B="meta-llama/Llama-3.2-3B"
export M8B="meta-llama/Llama-3.1-8B"

rt() {  # round trip
    local gpu="$1" exp="$2" tag="$3" in="$4"
    if [[ -z "$gpu" || -z "$exp" || -z "$tag" || ! -f "$in" ]]; then
        echo "rt: usage: rt <gpu> <experiment> <tag> <input-file> [options]  (gpu='$gpu', input='$in')" >&2
        echo "rt: source this file from the repository root and check that the dataset exists" >&2
        return 1
    fi
    shift 4
    bash scripts/roundtrip_search.sh --gpu "$gpu" --input "$in" --experiment "$exp" \
        --out-dir "$OUTPUTS/$exp/$tag" --log-dir "$BASE/logs/$exp/$tag" "$@"
}

gs() {  # grid search (compression only)
    local gpu="$1" exp="$2" tag="$3" in="$4"
    if [[ -z "$gpu" || -z "$exp" || -z "$tag" || ! -f "$in" ]]; then
        echo "gs: usage: gs <gpu> <experiment> <tag> <input-file> [options]  (gpu='$gpu', input='$in')" >&2
        echo "gs: source this file from the repository root and check that the dataset exists" >&2
        return 1
    fi
    shift 4
    bash scripts/grid_search.sh --gpu "$gpu" --input "$in" --experiment "$exp" \
        --out-dir "$OUTPUTS/$exp/$tag" --log-dir "$BASE/logs/$exp/$tag" "$@"
}

bgrun() {  # background run: bgrun <log-name> '<commands, single-quoted>'
    local name="$1"; shift
    if [[ -z "$name" || -z "$GPU" ]]; then
        echo "bgrun: usage: GPU=<n>; bgrun <log-name> '<commands>'" >&2; return 1
    fi
    mkdir -p results/logs
    nohup bash -c "source scripts/experiments_env.sh; GPU=$GPU; $*" > "results/logs/$name.log" 2>&1 &
    echo "started PID $! -> results/logs/$name.log   (tail -f results/logs/$name.log)"
}
