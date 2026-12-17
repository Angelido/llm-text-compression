"""cli_parser.py — CLI argument parser for the LLM compression tool."""
from __future__ import annotations

import argparse


def parse_enc_param_argument(value: str) -> int | str:
    """Parse a ``K|auto`` encoding-parameter CLI value."""
    normalized = value.strip().lower()
    if normalized == "auto":
        return "auto"
    try:
        v = int(normalized)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Expected a non-negative integer or 'auto'."
        ) from exc
    if v < 0:
        raise argparse.ArgumentTypeError(
            f"Expected a non-negative integer or 'auto', got {v}."
        )
    return v


def parse_max_rank_argument(value: str) -> int | str:
    """
    Parse the ``--max-rank`` CLI value.

    Accepted values:
    - ``auto``: select the optimal threshold automatically at compression time
      by minimising the estimated rank-stream + overflow byte cost.
    - A positive integer K: fixed explicit threshold.
    """
    normalized = value.strip().lower()
    if normalized == "auto":
        return "auto"
    try:
        v = int(normalized)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Expected a positive integer or 'auto'."
        ) from exc
    if v <= 0:
        raise argparse.ArgumentTypeError("Expected a positive integer or 'auto'.")
    return v

_TOOL_VERSION = "0.1.0"
_FORMAT_VERSION = 11


def build_parser() -> argparse.ArgumentParser:
    """Build and return the fully configured CLI argument parser."""

    parser = argparse.ArgumentParser(
        description=(
            "Compress or decompress a corpus file using a Large Language "
            "Model (LLM)."
        )
    )

    parser.add_argument(
        "--version",
        action="version",
        version=f"llm-compressor {_TOOL_VERSION} (format v{_FORMAT_VERSION})",
    )

    # Mutually exclusive groups are declared only for options that still require
    # argparse-level exclusivity before custom validation runs.
    mode_group = parser.add_mutually_exclusive_group(required=True)
    log_mode_group = parser.add_mutually_exclusive_group()

    # -------------------------------------------------------------------------
    # Mode selection
    # Exactly one of ``-C`` or ``-D`` must be supplied.
    # -------------------------------------------------------------------------
    mode_group.add_argument(
        "-C",
        action="store_true",
        dest="compress",
        help="Run in compression mode."
    )
    mode_group.add_argument(
        "-D",
        action="store_true",
        dest="decompress",
        help="Run in decompression mode."
    )
    mode_group.add_argument(
        "-L", "--list",
        action="store_true",
        dest="list_archive",
        default=False,
        help="List contents of an archive file (.llma) without decompressing.",
    )

    # -------------------------------------------------------------------------
    # Logging options
    # -------------------------------------------------------------------------
    parser.add_argument(
        "--verbose", "-v",
        type=int,
        default=1,
        choices=[0, 1, 2],
        dest="verbosity",
        help=(
            "Logging verbosity level. "
            "0 = errors only, 1 = informational (default), 2 = debug."
        )
    )
    parser.add_argument(
        "--log-file", "-l",
        type=str,
        default=None,
        dest="log_file",
        help=(
            "Absolute or relative path to a persistent log file. "
            "When omitted, log output is written exclusively to the console."
        )
    )
    log_mode_group.add_argument(
        "--force-overwrite-logging", "-f",
        action="store_true",
        dest="force_overwrite_logging",
        help=(
            "Silently overwrite the log file specified by '--log-file' "
            "if it already exists. Mutually exclusive with '--append-logging'."
        )
    )
    log_mode_group.add_argument(
        "--append-logging", "-a",
        action="store_true",
        dest="append_logging",
        help=(
            "Append new log entries to the existing log file instead of "
            "overwriting it. Mutually exclusive with "
            "'--force-overwrite-logging'."
        )
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        default=False,
        dest="stats",
        help=(
            "Collect and save rank statistics during compression. "
            "Writes a JSON file and a text summary to --stats-dir."
        )
    )
    parser.add_argument(
        "--stats-dir",
        type=str,
        default="./results/stats",
        dest="stats_dir",
        help=(
            "Directory for statistics output files. "
            "Default: './results/stats'."
        )
    )
    parser.add_argument(
        "--save-results", "-s",
        action="store_true",
        dest="save_results",
        help=(
            "Save execution results for the current run to a CSV file."
        )
    )
    parser.add_argument(
        "--experiment",
        type=str,
        default="",
        dest="experiment",
        help=(
            "Free-form label of the experiment campaign this run belongs to "
            "(e.g. 'v_sweep', 'T_sweep'). Written to the 'experiment' column "
            "of results.csv and timings.csv. Default: empty."
        )
    )
    parser.add_argument(
        "--save-results-base-dir",
        type=str,
        default="./results",
        dest="save_results_base_dir",
        help=(
            "Base directory for saving execution results CSV files. "
            "Default: './results'."
        )
    )


    # -------------------------------------------------------------------------
    # Path options
    # -------------------------------------------------------------------------
    parser.add_argument(
        "--base-dir",
        type=str,
        default=".",
        dest="base_dir",
        help=(
            "Root directory that anchors all relative input paths. "
            "Input files must reside within this directory. "
            "Default: '.' (current working directory)."
        )
    )
    parser.add_argument(
        "--input-file",
        type=str,
        required=True,
        dest="input_file",
        help=(
            "Path to the input file, expressed relative to '--base-dir'. "
            "Absolute paths and paths that escape '--base-dir' are rejected."
        )
    )
    parser.add_argument(
        "--encoding", "-e",
        type=str,
        default="utf-8",
        dest="encoding",
        help=(
            "Character encoding of the input file. "
            "Must be a codec name recognised by Python's ``codecs`` module. "
            "Default: 'utf-8'."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./outputs",
        dest="output_dir",
        help=(
            "Directory in which compressed or decompressed output files will be "
            "written. The directory is created automatically if it does not "
            "exist. Default: './outputs'."
        )
    )
    parser.add_argument(
        "--output-file",
        type=str,
        default=None,
        dest="output_file",
        help=(
            "Destination filename, expressed relative to '--output_dir'. "
            "When omitted, the input filename is reused after stripping only "
            "recognised trailing extensions. The compressor may append its own "
            "format-specific extension as appropriate."
        )
    )
    parser.add_argument(
        "--force-overwrite-output", "-fo",
        action="store_true",
        dest="force_overwrite_output",
        help=(
            "Silently overwrite the output file if it already exists. "
        )
    )
    parser.add_argument(
        "--remove-input", "-r",
        action="store_true",
        help=(
            "Remove the original input file after a successful compression "
            "or decompression."
        ),
    )
    parser.add_argument(
        "--dry-run", "-n",
        action="store_true",
        dest="dry_run",
        help=(
            "Run the full pipeline (tokenisation, inference, encoding) but skip "
            "writing the output file to disk. All metrics and CSV rows are still "
            "produced. Useful for benchmarking configurations without I/O side-effects."
        ),
    )
    parser.add_argument(
        "--precise-timing",
        action="store_true",
        dest="precise_timing",
        help=(
            "Enable device synchronization (CUDA/MPS) around timed sections for "
            "accurate wall-clock measurements. Disabled by default because sync "
            "stalls the accelerator pipeline and inflates runtime — do not use "
            "for real benchmarks, only for profiling individual kernel times."
        ),
    )

    # -------------------------------------------------------------------------
    # Model and tokenizer options
    # -------------------------------------------------------------------------
    parser.add_argument(
        "--tokenizer-name",
        type=str,
        default="meta-llama/Llama-3.2-1B",
        dest="tokenizer_name",
        help=(
            "Name or path of the tokenizer to use (HuggingFace Hub ID or "
            "local directory). Default: 'meta-llama/Llama-3.2-1B'."
        )
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="meta-llama/Llama-3.2-1B",
        dest="model_name",
        help=(
            "Name or path of the causal language model to use (HuggingFace "
            "Hub ID or local directory). For quantized models (AWQ, GPTQ) "
            "supply the quantized checkpoint path here. "
            "Default: 'meta-llama/Llama-3.2-1B'."
        )
    )
    parser.add_argument(
        "--quantization", "-q",
        type=str,
        default="none",
        choices=["none", "4bit", "8bit", "awq", "gptq"],
        dest="quantization",
        help=(
            "Quantization method for the model. "
            "'none': full precision (default). "
            "'4bit'/'8bit': bitsandbytes quantization (requires bitsandbytes). "
            "'awq': AWQ 4-bit (requires autoawq; model must be a quantized checkpoint). "
            "'gptq': GPTQ (requires auto-gptq; model must be a quantized checkpoint)."
        )
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["float32", "bfloat16", "float16"],
        dest="dtype",
        help=(
            "Data type to use for model weights and computation. "
            "Choices: 'float32', 'bfloat16', 'float16'. "
            "Default: 'bfloat16' (recommended for modern GPUs; same dynamic range "
            "as float32 with half the memory and faster computation)."
        )
    )
    parser.add_argument(
        "--windows-size", "-w",
        type=int,
        default=512,
        dest="window_size",
        help=(
            "Maximum number of tokens for each window. "
            "Default: 512."
        )
    )
    parser.add_argument(
        "--batch-size", "-b",
        type=int,
        default=32,
        dest="batch_size",
        help=(
            "Number of samples to process in each batch. "
            "Default: 32."
        )

    )
    parser.add_argument(
        "--mask-ratio", "-p",
        type=float,
        default=1.0,
        dest="mask_ratio",
        help=(
            "Fraction of tokens to encode in each window (suffix). "
            "Must be in the range (0, 1]. Default: 1.0 (encode all tokens; "
            "BOS serves as the sole context). "
            "Mutually exclusive with --context-tokens."
        )
    )
    parser.add_argument(
        "--context-tokens",
        type=int,
        default=None,
        dest="context_tokens",
        help=(
            "Fixed number of raw context tokens to keep at the start of each "
            "window (not encoded). 0 = encode all tokens (BOS serves as context). "
            "Must be >= 0 and < --windows-size. "
            "Mutually exclusive with --mask-ratio."
        )
    )

    # -------------------------------------------------------------------------
    # Compression options
    # -------------------------------------------------------------------------

    parser.add_argument(
        "--compressor",
        type=str,
        default=None,
        choices=["zstd", "bzip2", "gzip", "lzma", "none"],
        dest="compressor",
        help=(
            "Outer compressor for the final binary blob. "
            "Supported values: 'zstd', 'bzip2', 'gzip', 'lzma', 'none'. "
            "When omitted, a per-encoding default is used: 'zstd' for varint and "
            "dense byte-level (k=8), None (no outer compression) for all others."
        )
    )
    parser.add_argument(
        "--level",
        type=int,
        default=None,
        dest="level",
        help=(
            "Compression level for the selected outer compressor. "
            "For zstd, valid levels are 1..22. "
            "For bzip2 and gzip, valid levels are 1..9. "
            "For lzma, valid levels are 0..9. "
            "When omitted, a compressor-specific default is used."
        )
    )
    parser.add_argument(
        "--device", "-d",
        type=str,
        default=None,
        dest="device",
        choices=["cpu", "cuda", "mps", "auto"],
        help=(
            "Device to use for compression. "
            "Choices: 'cpu', 'cuda', 'mps', 'auto'. "
            "If omitted, the program selects a device automatically. "
            "In decompression mode, the device is determined from the file "
            "header."
        )
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        default=False,
        dest="trust_remote_code",
        help=(
            "Allow executing custom model code from the HuggingFace Hub "
            "(trust_remote_code=True). Disabled by default for security."
        )
    )
    parser.add_argument(
        "--progress",
        action="store_true",
        default=False,
        dest="show_progress",
        help=(
            "Show tqdm progress bars during rank inference / reconstruction. "
            "Off by default."
        )
    )
    parser.add_argument(
        "--masked-tokens-block-size",
        type=int,
        default=512,
        dest="masked_tokens_block_size",
        help=(
            "Number of compressed positions to process in one vectorized "
            "rank-computation block. Larger values use more GPU memory. "
            "Default: 512. Only relevant in compression mode."
        )
    )
    parser.add_argument(
        "--max-rank",
        type=parse_max_rank_argument,
        default=None,
        dest="max_rank",
        metavar="K|auto",
        help=(
            "Maximum rank value to encode directly in the rank stream. "
            "Tokens whose rank exceeds this threshold are replaced by an escape "
            "symbol and stored in a per-window overflow list. "
            "Use 'auto' to select the optimal threshold automatically by "
            "minimising the estimated rank-stream + overflow byte cost. "
            "When omitted, all ranks are encoded directly (standard mode)."
        )
    )
    parser.add_argument(
        "--rank-encoding",
        type=str,
        default="expgolomb",
        choices=["expgolomb", "varint", "rice", "rle", "twostream", "egk", "zeta", "dense", "delta",
                 "unary", "gamma"],
        dest="rank_encoding",
        help=(
            "Encoding for the rank stream inside the binary blob. "
            "'expgolomb' (default): bit-packed exp-Golomb k=0. "
            "'varint': byte-aligned LEB128, one byte per rank. "
            "'rice': Golomb-Rice with parameter k (set via --rice-k); "
            "use with --max-rank to bound the unary prefix length. "
            "'unary': alias for rice k=0 (unary coding). "
            "'gamma': alias for egk k=1 (Elias gamma coding). "
            "'rle': zero-run-length + exp-Golomb for non-zero ranks; "
            "efficient when rank-0 is very frequent. "
            "'twostream': separate flag stream (is_zero?) from non-zero rank stream; "
            "helps the outer compressor exploit zero-run structure independently."
        )
    )
    parser.add_argument(
        "--rice-k",
        type=parse_enc_param_argument,
        default=0,
        dest="rice_k",
        metavar="K|auto",
        help=(
            "Golomb-Rice parameter k. Only used with --rank-encoding rice. "
            "k=0: unary coding. Use 'auto' to select k automatically. Default: 0."
        )
    )
    parser.add_argument(
        "--eg-k",
        type=parse_enc_param_argument,
        default=0,
        dest="eg_k",
        metavar="K|auto",
        help=(
            "Exp-Golomb k parameter. Only used with --rank-encoding egk. "
            "k=0 is identical to expgolomb. Use 'auto' to select automatically. Default: 0."
        )
    )
    parser.add_argument(
        "--zeta-k",
        type=parse_enc_param_argument,
        default=2,
        dest="zeta_k",
        metavar="K|auto",
        help=(
            "Zeta code k parameter (k>=1). Only used with --rank-encoding zeta. "
            "k=1=gamma, k=2-3 typical. Use 'auto' to select automatically. Default: 2."
        )
    )
    parser.add_argument(
        "--sc-s",
        type=parse_enc_param_argument,
        default=None,
        dest="sc_s",
        metavar="K|auto",
        help=(
            "(s,c)-dense stop-value count s in [1, 2^k−1]. Only used with "
            "--rank-encoding dense. Use 'auto' or omit to select automatically "
            "(optimised over the actual rank distribution). Default: auto."
        )
    )
    parser.add_argument(
        "--sc-k",
        type=parse_enc_param_argument,
        default=8,
        dest="sc_k",
        metavar="K|auto",
        help=(
            "(s,c)-dense alphabet width in bits; alphabet size = 2^k, k ∈ {1..8}. "
            "Only used with --rank-encoding dense. Use 'auto' to search all k values. "
            "Default: 8 (byte-level)."
        )
    )
    parser.add_argument(
        "--sc-c",
        type=int,
        default=None,
        dest="sc_c",
        metavar="K",
        help=(
            "(s,c)-dense continuation count c ∈ [1, 2^k−1]. Only used with "
            "--rank-encoding dense. When given, s is derived as 2^k − c. "
            "When --sc-k auto is also given, the best k is searched for the fixed c."
        )
    )
    parser.add_argument(
        "--multi-compress",
        action="store_true",
        default=False,
        dest="multi_compress",
        help=(
            "Compress the rank stream with every built-in outer compressor in "
            "one pass and write one output file per variant. The LLM inference "
            "and payload encoding run only once; only the outer compression step "
            "is repeated. Built-in variants: zstd-9, zstd-22, bzip2-9, gzip-9, "
            "lzma-9. Ignores --compressor and --level."
        )
    )

    # -------------------------------------------------------------------------
    # Arithmetic-coding options
    # -------------------------------------------------------------------------
    parser.add_argument(
        "--ac",
        action="store_true",
        default=False,
        dest="ac",
        help=(
            "Use the arithmetic-coding pipeline (AC Option B) instead of the "
            "default rank-based pipeline. Encodes each token directly against "
            "the LLM's softmax distribution via a range coder, targeting the "
            "model's cross-entropy (~2.0–2.2 bits/token for Llama-3-8B). "
            "Output extension: .llmac (no outer compressor)."
        )
    )
    parser.add_argument(
        "--ac-total",
        type=int,
        default=1 << 23,
        dest="ac_total",
        metavar="M",
        help=(
            "Probability mass total for the AC range coder (default: 8388608 = 2^23). "
            "Must be >= vocabulary size and identical at compression and decompression. "
            "Only used with --ac."
        )
    )
    parser.add_argument(
        "--ac-coder",
        type=str,
        default="rans",
        choices=["range", "rans"],
        dest="ac_coder",
        help=(
            "Entropy coder for the AC pipeline (default: rans). "
            "'rans': rANS via the constriction library "
            "(pip install constriction; https://github.com/bamler-lab/constriction). "
            "'range': byte-oriented range coder (built-in, no extra deps). "
            "The coder type is stored in the .llmac header; decompression "
            "uses whatever coder was used at compression time. "
            "Only used with --ac -C."
        )
    )

    parser.add_argument(
        "--kv",
        action="store_true",
        default=False,
        dest="kv",
        help=(
            "Use the symmetric KV-cache pipeline for rank coding. "
            "Both compression and decompression process tokens one at a time using "
            "cached KV states; this guarantees bitwise-identical logits between the "
            "two sides. Compression is slower (no batched forward pass), but "
            "decompression is faster. The flag is stored in the file header and "
            "decompression selects the correct path automatically."
        )
    )

    # ── Archive options ────────────────────────────────────────────────────
    parser.add_argument(
        "--extract-file",
        dest="extract_file",
        default=None,
        metavar="NAME_OR_INDEX",
        help=(
            "Extract a single file from a .llma archive by its relative path "
            "or zero-based index. Used with -D on an archive input."
        ),
    )

    # ── Random access / seek table ─────────────────────────────────────────
    parser.add_argument(
        "--random-access",
        "-ra",
        action="store_true",
        default=False,
        dest="random_access",
        help=(
            "Embed a seek table in the output file, enabling O(1) random access "
            "to any window. Applies to all formats without an outer compressor "
            "(expgolomb, rice, rle, twostream, AC). Ignored with warning for "
            "varint+outer-compressor mode."
        ),
    )
    parser.add_argument(
        "--window-start",
        type=int,
        default=None,
        dest="window_start",
        metavar="K",
        help=(
            "Decompress only windows starting from K (0-based, inclusive). "
            "Use with --window-end to specify a range. Requires a .llm or .llmac "
            "file (no outer compressor). If the file has no seek table, a "
            "warning is printed and sequential scanning is used."
        ),
    )
    parser.add_argument(
        "--window-end",
        type=int,
        default=None,
        dest="window_end",
        metavar="L",
        help=(
            "Decompress only windows up to L (0-based, inclusive). "
            "Use with --window-start to specify a range."
        ),
    )

    # -------------------------------------------------------------------------
    # Model optimisation flags
    # -------------------------------------------------------------------------
    parser.add_argument(
        "--compile",
        action="store_true",
        dest="compile",
        help=(
            "Apply torch.compile(mode='reduce-overhead') to the model before "
            "inference. Requires PyTorch >= 2.0. The first forward pass incurs "
            "a one-time compilation cost; subsequent passes are faster. "
            "Most beneficial for large inputs with many windows."
        )
    )
    parser.add_argument(
        "--flash-attention",
        action="store_true",
        dest="flash_attention",
        help=(
            "Use Flash Attention 2 for the model forward pass "
            "(attn_implementation='flash_attention_2'). "
            "Prerequisites: CUDA device, float16 or bfloat16 dtype, and the "
            "'flash-attn' package installed. "
            "For the rank pipeline, pass this flag to BOTH compress and decompress "
            "so both sides use identical attention implementations and produce "
            "bit-exact logits. "
            "Not applicable to the AC pipeline (always uses eager attention)."
        )
    )

    # -------------------------------------------------------------------------
    # LoRA fine-tuning flags (compression only)
    # -------------------------------------------------------------------------
    lora_group = parser.add_argument_group(
        "LoRA fine-tuning",
        "Train or load a LoRA adapter to improve compression by adapting the model "
        "to the input text's distribution. The adapter is embedded (zstd-compressed) "
        "in the output file so decompression is fully self-contained. "
        "Requires the 'peft' package: pip install peft."
    )
    lora_group.add_argument(
        "--lora-train",
        action="store_true",
        dest="lora_train",
        help=(
            "Train a LoRA adapter on the input text before compressing. "
            "Only the adapter parameters are updated; the base model is frozen. "
            "The adapter is embedded in the compressed file."
        )
    )
    lora_group.add_argument(
        "--lora-train-file",
        default=None,
        dest="lora_train_file",
        metavar="PATH",
        help=(
            "Train the LoRA adapter on an external file instead of the input text. "
            "Useful when you have a domain corpus to adapt to. "
            "The adapter is still embedded in the compressed file. "
            "Requires --lora-train."
        )
    )
    lora_group.add_argument(
        "--lora-sample",
        default=None,
        dest="lora_sample",
        metavar="N",
        help=(
            "Use only the first N characters of the training text (input or "
            "--lora-train-file). If N is a float in (0, 1], it is interpreted "
            "as a fraction of the total text (e.g. 0.1 = first 10%%). "
            "If N is an integer > 1, it is the number of characters. "
            "Useful to reduce training time on large files. Requires --lora-train."
        )
    )
    lora_group.add_argument(
        "--lora-only",
        action="store_true",
        dest="lora_only",
        help=(
            "Train (and optionally save with --lora-save) the LoRA adapter, "
            "then exit without compressing. "
            "Use --lora-save to persist the adapter for later use with --lora-path."
        )
    )
    lora_group.add_argument(
        "--lora-path",
        default=None,
        dest="lora_path",
        metavar="PATH",
        help=(
            "Load a pre-trained LoRA adapter from PATH instead of training one. "
            "PATH should be a directory produced by peft's save_pretrained() "
            "or from a previous run with --lora-save. "
            "The adapter is embedded in the compressed file."
        )
    )
    lora_group.add_argument(
        "--lora-save",
        default=None,
        dest="lora_save",
        metavar="PATH",
        help=(
            "After training (--lora-train), also save the adapter to PATH on disk "
            "for reuse with --lora-path on future runs."
        )
    )
    lora_group.add_argument(
        "--lora-r",
        type=int,
        default=4,
        dest="lora_r",
        metavar="INT",
        help="LoRA rank r. Smaller = smaller adapter, less capacity. Default: 4."
    )
    lora_group.add_argument(
        "--lora-epochs",
        type=int,
        default=1,
        dest="lora_epochs",
        metavar="INT",
        help="Training epochs over the input text. Default: 1."
    )
    lora_group.add_argument(
        "--lora-lr",
        type=float,
        default=5e-4,
        dest="lora_lr",
        metavar="FLOAT",
        help="Learning rate for LoRA training. Default: 5e-4."
    )
    lora_group.add_argument(
        "--lora-targets",
        default="q_proj,v_proj",
        dest="lora_targets",
        metavar="MODULES",
        help=(
            "Comma-separated list of module names to apply LoRA to. "
            "Default: 'q_proj,v_proj'. Add 'k_proj,o_proj' for more capacity."
        )
    )

    return parser


# Alias used by tests and external callers
build_argument_parser = build_parser
