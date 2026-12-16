"""csv_logging.py — CSV schema, row construction, file writing, and run summary."""
from __future__ import annotations

import csv
import logging
from datetime import datetime
from pathlib import Path

import torch
import transformers

from formats.llm_file_format import FORMAT_VERSION as _FORMAT_VERSION

_TORCH_VERSION         = torch.__version__
_TRANSFORMERS_VERSION  = transformers.__version__


# ====================================================
# Fixed column schemas
# ====================================================

# Fixed column schema for results.csv — covers both AC and rank pipelines.
# Fields that don't apply to a given run are written as empty string.
# fmt: off
RESULTS_COLUMNS: list[str] = [
    # Identity
    "run_id", "timestamp", "pipeline", "mode", "experiment", "inference_mode", "success",
    "format_version", "torch_version", "transformers_version",
    # Paths
    "input_path", "output_path", "input_file",
    # Model / hardware
    "device", "model_name", "tokenizer_name", "dtype", "quantization",
    # Window / masking
    "window_size", "batch_size",
    "mask_mode", "mask_ratio", "context_tokens",
    "context_tokens_per_window", "mask_ratio_actual",
    # Rank-pipeline settings
    "compressor", "level", "rank_encoding", "max_rank", "rice_k",
    "eg_k", "zeta_k", "sc_k", "sc_s", "sc_c",
    "masked_tokens_block_size",
    # AC-pipeline settings
    "ac_total", "ac_coder",
    # Run flags
    "precise_timing",
    # Size & compression
    "input_size_bytes", "raw_blob_bytes", "output_size_bytes",
    "header_bytes", "visible_bytes", "rank_stream_bytes",
    "compression_ratio", "payload_compression_ratio", "raw_blob_ratio", "outer_compressor_gain", "space_saving_percent",
    # Token-level metrics
    "num_tokens_total", "num_masked_tokens",
    "num_windows", "has_seek_table",
    "bits_per_token", "theoretical_bits_per_token",
    "rank_0_rate", "mean_rank",
    # LoRA adapter
    "lora_used", "lora_mode",
    "lora_r", "lora_epochs", "lora_lr", "lora_targets",
    "lora_train_chars", "lora_adapter_bytes",
    # Character-level metrics (with and without header overhead)
    "num_chars",
    "bits_per_byte", "bits_per_char",
    "payload_bits_per_token", "payload_bits_per_byte", "payload_bits_per_char",
    # Timing & throughput
    "total_external_seconds", "core_pipeline_seconds",
    "throughput_reference", "total_throughput_mib_s", "core_throughput_mib_s",
    "remove_input_seconds",
]

# Fixed column schema for timings.csv — superset of all pipeline timing keys.
TIMINGS_COLUMNS: list[str] = [
    # Identity
    "run_id", "timestamp", "pipeline", "mode", "experiment", "inference_mode", "success",
    "format_version", "torch_version", "transformers_version",
    # Paths
    "input_path", "output_path",
    # Config (for filtering/grouping without joining results.csv)
    "device", "model_name", "dtype", "quantization",
    "window_size", "mask_mode", "mask_ratio", "context_tokens",
    "context_tokens_per_window", "mask_ratio_actual",
    "compressor", "level", "rank_encoding",
    # Run flags
    "precise_timing",
    # ── Common setup ──────────────────────────────────────────────────────────
    "device_selection_seconds",
    "model_tokenizer_load_seconds",
    "model_move_to_device_seconds",
    "read_input_seconds",
    "tokenization_seconds",
    "windowing_seconds",
    # ── LoRA ──────────────────────────────────────────────────────────────────
    "lora_seconds",
    "lora_used", "lora_mode", "lora_train_chars", "lora_adapter_bytes",
    # ── AC compress ───────────────────────────────────────────────────────────
    "inference_and_encoding_seconds",
    "model_forward_seconds",
    "encoding_overhead_seconds",
    "blob_build_seconds",
    # ── AC decompress ─────────────────────────────────────────────────────────
    "parse_header_seconds",
    "inference_and_decoding_seconds",
    "detokenization_seconds",
    # ── Rank compress ─────────────────────────────────────────────────────────
    "masking_seconds",
    "rank_inference_seconds",
    "rank_model_forward_seconds",
    "rank_vectorized_seconds",
    "rank_phase_overhead_seconds",
    "payload_encoding_seconds",
    "header_build_seconds",
    "header_serialization_seconds",
    "binary_blob_build_seconds",
    "outer_compression_seconds",
    "stats_collection_seconds",
    # ── Common output ─────────────────────────────────────────────────────────
    "write_output_seconds",
    "total_full_internal_seconds",
    "core_pipeline_seconds",
    "total_external_seconds",
    "remove_input_seconds",
    # ── Derived / metrics (handy for quick analysis without joining) ──────────
    "num_tokens_total",
    "num_masked_tokens",
    "num_windows",
    "has_seek_table",
    "bits_per_token",
    "theoretical_bits_per_token",
    "rank_0_rate",
    "mean_rank",
    "num_chars",
    "bits_per_byte", "bits_per_char",
    "payload_bits_per_token", "payload_bits_per_byte", "payload_bits_per_char",
    "header_bytes",
    "visible_bytes",
    "rank_stream_bytes",
    "input_size_bytes",
    "output_size_bytes",
    "total_throughput_mib_s",
    "core_throughput_mib_s",
]
# fmt: on

# Archive CSV columns — extend base columns with archive_path and rel_path.
ARCHIVE_RESULTS_COLUMNS: list[str] = ["archive_path", "rel_path"] + RESULTS_COLUMNS
ARCHIVE_TIMINGS_COLUMNS: list[str] = ["archive_path", "rel_path"] + TIMINGS_COLUMNS


# ====================================================
# Internal helpers
# ====================================================

def _build_run_id() -> str:
    """Unique run ID: YYYYMMDD_HHMMSS_microseconds."""
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def _inference_mode(args, internal_timings) -> str:
    """'TF' (teacher forcing) or 'KV' (KV cache).

    Compression: from --kv.  Decompression: read from the file header and
    stored by the decompressor in ``internal_timings['inference_mode']``.
    """
    if getattr(args, "compress", False):
        return "KV" if getattr(args, "kv", False) else "TF"
    return internal_timings.get("inference_mode") or ""


def _resolve_mask_display(args) -> tuple[str, object, object]:
    """
    Return ``(mask_mode, mask_ratio_val, context_tokens_val)`` for the run.

    In compress mode one value is populated and the other is None.
    In decompress mode all three are ``'-'`` (values live in the compressed file).
    """
    if not getattr(args, "compress", False):
        return "-", "-", "-"
    ct = getattr(args, "context_tokens", None)
    mr = getattr(args, "mask_ratio", None)
    if ct is not None:
        return "context_tokens", None, ct
    return "mask_ratio", mr, None


def _compute_context_tokens_per_window(args) -> int | None:
    """
    Concrete number of original (non-BOS) context tokens per window.

    Returns 0 for full-mask / BOS-only mode. Returns None if window_size is
    unknown (decompression mode).
    """
    if not getattr(args, "compress", False):
        return None
    ws = getattr(args, "window_size", None)
    if ws is None:
        return None
    ct = getattr(args, "context_tokens", None)
    mr = getattr(args, "mask_ratio", None)
    if ct is not None:
        return 0 if ct == 0 else min(ct, ws - 1)
    if mr is None or mr >= 1.0:
        return 0  # BOS mode — no original context tokens
    return max(0, ws - round(ws * mr))


def _compute_mask_ratio_actual(args) -> float | None:
    """
    Fraction of window tokens that are compressed (concrete, after rounding).

    Derived from context_tokens_per_window; returns None in decompress mode.
    """
    ctp = _compute_context_tokens_per_window(args)
    ws = getattr(args, "window_size", None)
    if ctp is None or ws is None or ws == 0:
        return None
    return (ws - ctp) / ws


def _compute_char_metrics(
    internal_timings: dict,
    input_size_bytes: int | None,
    output_size_bytes: int | None,
) -> dict:
    """Compute character-level and payload compression metrics."""
    num_chars     = internal_timings.get("num_chars")
    num_tokens    = internal_timings.get("num_tokens_total")
    header_bytes  = internal_timings.get("header_bytes")

    out_bits = output_size_bytes * 8 if output_size_bytes else None
    payload_bytes = (
        (output_size_bytes - header_bytes)
        if (output_size_bytes is not None and header_bytes is not None)
        else None
    )
    payload_bits = payload_bytes * 8 if payload_bytes is not None else None

    def _div(a, b):
        return (a / b) if (a is not None and b) else None

    return {
        "num_chars":             num_chars,
        "bits_per_byte":         _div(out_bits, input_size_bytes),
        "bits_per_char":         _div(out_bits, num_chars),
        "payload_bits_per_token": _div(payload_bits, num_tokens),
        "payload_bits_per_byte": _div(payload_bits, input_size_bytes),
        "payload_bits_per_char": _div(payload_bits, num_chars),
    }


# ====================================================
# Throughput helpers
# ====================================================

def compute_throughput_mib_s(
    size_bytes: int | None,
    elapsed_seconds: float | None,
) -> float | None:
    if size_bytes is None or elapsed_seconds is None or elapsed_seconds <= 0:
        return None
    return (size_bytes / (1024 * 1024)) / elapsed_seconds


def select_throughput_size_bytes(
    args,
    input_size_bytes: int | None,
    output_size_bytes: int | None,
) -> int | None:
    if getattr(args, "compress", False):
        return input_size_bytes
    return output_size_bytes


def select_throughput_reference(args) -> str:
    if getattr(args, "compress", False):
        return "input_original"
    return "output_reconstructed"


# ====================================================
# Row construction
# ====================================================

def build_results_row(
    args,
    rc: bool,
    total_external_seconds: float,
    remove_input_seconds: float,
    internal_timings: dict[str, float],
    input_size_bytes: int | None,
    output_size_bytes: int | None,
) -> dict:
    c      = getattr(args, "compress", False)
    is_ac  = getattr(args, "ac", False)
    pipeline = "ac" if is_ac else "rank"
    mask_mode, mask_ratio_val, context_tokens_val = _resolve_mask_display(args)

    core_pipeline_seconds  = internal_timings.get("core_pipeline_seconds")
    throughput_size_bytes  = select_throughput_size_bytes(args, input_size_bytes, output_size_bytes)
    throughput_reference   = select_throughput_reference(args)
    total_throughput_mib_s = compute_throughput_mib_s(throughput_size_bytes, total_external_seconds)
    core_throughput_mib_s  = compute_throughput_mib_s(throughput_size_bytes, core_pipeline_seconds)

    compression_ratio     = None
    space_saving_percent  = None
    raw_blob_bytes        = internal_timings.get("raw_blob_bytes") if c else None
    raw_blob_ratio        = None
    outer_compressor_gain = None
    if (
        c
        and input_size_bytes is not None
        and output_size_bytes is not None
        and output_size_bytes > 0
        and input_size_bytes > 0
    ):
        compression_ratio    = input_size_bytes / output_size_bytes
        space_saving_percent = 100.0 * (1.0 - output_size_bytes / input_size_bytes)
        if raw_blob_bytes and raw_blob_bytes > 0:
            raw_blob_ratio        = input_size_bytes / raw_blob_bytes
            outer_compressor_gain = raw_blob_bytes / output_size_bytes

    _lora_adapter_bytes = internal_timings.get("lora_adapter_bytes") or 0
    payload_compression_ratio = None
    if (
        c
        and _lora_adapter_bytes > 0
        and input_size_bytes is not None
        and output_size_bytes is not None
        and input_size_bytes > 0
    ):
        _payload_only = output_size_bytes - _lora_adapter_bytes
        if _payload_only > 0:
            payload_compression_ratio = input_size_bytes / _payload_only

    rank_c = c and not is_ac  # rank-compress specific fields

    return {
        "run_id":           "",          # filled by save_run_csvs with shared ID
        "timestamp":        datetime.now().isoformat(timespec="seconds"),
        "pipeline":         pipeline,
        "mode":             "C" if c else "D",
        "experiment":       getattr(args, "experiment", "") or "",
        "inference_mode":   _inference_mode(args, internal_timings),
        "success":          rc,
        "format_version":       _FORMAT_VERSION,
        "torch_version":        _TORCH_VERSION,
        "transformers_version": _TRANSFORMERS_VERSION,
        "input_path":       str(getattr(args, "input_path",  None) or Path(getattr(args, "input_file",  "") or "")),
        "output_path":      str(getattr(args, "output_path", None) or Path(getattr(args, "output_file", "") or "")),
        "input_file":       (getattr(args, "input_path", None) or Path(getattr(args, "input_file", "") or "")).stem,
        "device":           getattr(args, "device", None)    if c else "-",
        "model_name":       getattr(args, "model_name", None) if c else "-",
        "tokenizer_name":   getattr(args, "tokenizer_name", None) if c else "-",
        "dtype":            getattr(args, "dtype", None)      if c else "-",
        "quantization":     getattr(args, "quantization", "none") if c else "-",
        "window_size":      getattr(args, "window_size", None) if c else "-",
        "batch_size":                getattr(args, "batch_size", None) if rank_c else (None if c else "-"),
        "mask_mode":                 mask_mode,
        "mask_ratio":                mask_ratio_val,
        "context_tokens":            context_tokens_val,
        "context_tokens_per_window": _compute_context_tokens_per_window(args),
        "mask_ratio_actual":         _compute_mask_ratio_actual(args),
        "compressor":       getattr(args, "compressor", None)   if rank_c else (None if c else "-"),
        "level":            getattr(args, "level", None)         if rank_c else (None if c else "-"),
        "rank_encoding":    getattr(args, "rank_encoding", None) if rank_c else (None if c else "-"),
        "max_rank":         getattr(args, "max_rank", None)      if rank_c else (None if c else "-"),
        "rice_k":           getattr(args, "rice_k", None)        if rank_c else (None if c else "-"),
        "eg_k":             getattr(args, "eg_k", None)          if rank_c else (None if c else "-"),
        "zeta_k":           getattr(args, "zeta_k", None)        if rank_c else (None if c else "-"),
        "sc_k":             getattr(args, "sc_k", None)          if rank_c else (None if c else "-"),
        "sc_s":             getattr(args, "sc_s", None)          if rank_c else (None if c else "-"),
        "sc_c":             getattr(args, "sc_c", None)          if rank_c else (None if c else "-"),
        "masked_tokens_block_size": getattr(args, "masked_tokens_block_size", None) if rank_c else (None if c else "-"),
        "ac_total":         getattr(args, "ac_total", None)   if (c and is_ac) else None,
        "ac_coder":         getattr(args, "ac_coder", "range") if (c and is_ac) else None,
        "precise_timing":   getattr(args, "precise_timing", False),
        "input_size_bytes":     input_size_bytes,
        "raw_blob_bytes":       raw_blob_bytes,
        "output_size_bytes":    output_size_bytes,
        "header_bytes":         internal_timings.get("header_bytes"),
        "visible_bytes":        internal_timings.get("visible_bytes")     if rank_c else None,
        "rank_stream_bytes":    internal_timings.get("rank_stream_bytes") if rank_c else None,
        "compression_ratio":    compression_ratio,
        "payload_compression_ratio": payload_compression_ratio,
        "raw_blob_ratio":       raw_blob_ratio,
        "outer_compressor_gain": outer_compressor_gain,
        "space_saving_percent": space_saving_percent,
        "num_tokens_total":     internal_timings.get("num_tokens_total"),
        "num_masked_tokens":    internal_timings.get("num_masked_tokens"),
        "num_windows":          internal_timings.get("num_windows"),
        "has_seek_table":       internal_timings.get("has_seek_table"),
        "bits_per_token":       internal_timings.get("bits_per_token"),
        "theoretical_bits_per_token": internal_timings.get("theoretical_bits_per_token"),
        "rank_0_rate":          internal_timings.get("rank_0_rate")  if rank_c else None,
        "mean_rank":            internal_timings.get("mean_rank")    if rank_c else None,
        "lora_used":            internal_timings.get("lora_used"),
        "lora_mode":            internal_timings.get("lora_mode"),
        "lora_r":               getattr(args, "lora_r", None)       if c else None,
        "lora_epochs":          getattr(args, "lora_epochs", None)  if c else None,
        "lora_lr":              getattr(args, "lora_lr", None)      if c else None,
        "lora_targets":         getattr(args, "lora_targets", None) if c else None,
        "lora_train_chars":     internal_timings.get("lora_train_chars"),
        "lora_adapter_bytes":   internal_timings.get("lora_adapter_bytes"),
        **_compute_char_metrics(internal_timings, input_size_bytes, output_size_bytes),
        "total_external_seconds":  total_external_seconds,
        "core_pipeline_seconds":   core_pipeline_seconds,
        "throughput_reference":    throughput_reference,
        "total_throughput_mib_s":  total_throughput_mib_s,
        "core_throughput_mib_s":   core_throughput_mib_s,
        "remove_input_seconds":    remove_input_seconds,
    }


def build_timings_row(
    args,
    rc: bool,
    total_external_seconds: float,
    remove_input_seconds: float,
    internal_timings: dict[str, float],
    input_size_bytes: int | None,
    output_size_bytes: int | None,
) -> dict:
    c      = getattr(args, "compress", False)
    is_ac  = getattr(args, "ac", False)
    pipeline = "ac" if is_ac else "rank"
    mask_mode, mask_ratio_val, context_tokens_val = _resolve_mask_display(args)

    core_pipeline_seconds  = internal_timings.get("core_pipeline_seconds")
    throughput_size_bytes  = select_throughput_size_bytes(args, input_size_bytes, output_size_bytes)
    total_throughput_mib_s = compute_throughput_mib_s(throughput_size_bytes, total_external_seconds)
    core_throughput_mib_s  = compute_throughput_mib_s(throughput_size_bytes, core_pipeline_seconds)

    rank_c = c and not is_ac

    return {
        "run_id":           "",          # filled by save_run_csvs with shared ID
        "timestamp":        datetime.now().isoformat(timespec="seconds"),
        "pipeline":         pipeline,
        "mode":             "compress" if c else "decompress",
        "experiment":       getattr(args, "experiment", "") or "",
        "inference_mode":   _inference_mode(args, internal_timings),
        "success":          rc,
        "format_version":       _FORMAT_VERSION,
        "torch_version":        _TORCH_VERSION,
        "transformers_version": _TRANSFORMERS_VERSION,
        "input_path":       str(args.input_path),
        "output_path":      str(args.output_path),
        "device":           getattr(args, "device", None)         if c else "-",
        "model_name":       getattr(args, "model_name", None)     if c else "-",
        "dtype":            getattr(args, "dtype", None)          if c else "-",
        "quantization":     getattr(args, "quantization", "none") if c else "-",
        "window_size":               getattr(args, "window_size", None)   if c else "-",
        "mask_mode":                 mask_mode,
        "mask_ratio":                mask_ratio_val,
        "context_tokens":            context_tokens_val,
        "context_tokens_per_window": _compute_context_tokens_per_window(args),
        "mask_ratio_actual":         _compute_mask_ratio_actual(args),
        "compressor":       getattr(args, "compressor", None)   if rank_c else (None if c else "-"),
        "level":            getattr(args, "level", None)         if rank_c else (None if c else "-"),
        "rank_encoding":    getattr(args, "rank_encoding", None) if rank_c else (None if c else "-"),
        "precise_timing":   getattr(args, "precise_timing", False),
        # All timing values from the pipeline (extras ignored by DictWriter).
        # Explicit fields below override any same-named key from internal_timings.
        **internal_timings,
        "total_external_seconds": total_external_seconds,
        "remove_input_seconds":   remove_input_seconds,
        "total_throughput_mib_s": total_throughput_mib_s,
        "core_throughput_mib_s":  core_throughput_mib_s,
        "input_size_bytes":       input_size_bytes,
        "output_size_bytes":      output_size_bytes,
    }


# ====================================================
# CSV file writing
# ====================================================

def append_row_to_csv(csv_path: Path, row: dict, fieldnames: list[str]) -> None:
    """Append ``row`` to ``csv_path`` using the fixed ``fieldnames`` schema.

    Keys in ``row`` not in ``fieldnames`` are silently ignored (extrasaction='ignore').
    Keys in ``fieldnames`` absent from ``row`` are written as empty string (restval='').
    The header row is written only when the file is first created or is empty.
    """
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    if not write_header:
        # Schema changed (e.g. new columns): migrate the existing file in place
        # so new rows never end up misaligned. Old rows get '' in new columns.
        with csv_path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            old_fields = reader.fieldnames or []
            if old_fields != list(fieldnames):
                old_rows = list(reader)
            else:
                old_rows = None
        if old_rows is not None:
            tmp = csv_path.with_suffix(csv_path.suffix + ".migrating")
            with tmp.open("w", newline="", encoding="utf-8") as out:
                w = csv.DictWriter(out, fieldnames=fieldnames,
                                   extrasaction="ignore", restval="")
                w.writeheader()
                w.writerows(old_rows)
            tmp.replace(csv_path)
    with csv_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
            extrasaction="ignore",
            restval="",
        )
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def save_run_csvs(
    args,
    rc: bool,
    total_external_seconds: float,
    remove_input_seconds: float,
    internal_timings: dict[str, float],
    input_size_bytes: int | None,
    output_size_bytes: int | None,
) -> None:
    results_csv_path = Path(args.save_results_base_dir) / "results.csv"
    timings_csv_path = Path(args.save_results_base_dir) / "timings.csv"

    # Generate a single run_id shared by both rows so they can be joined later.
    run_id = _build_run_id()

    results_row = build_results_row(
        args, rc, total_external_seconds, remove_input_seconds,
        internal_timings, input_size_bytes, output_size_bytes,
    )
    results_row["run_id"] = run_id

    timings_row = build_timings_row(
        args, rc, total_external_seconds, remove_input_seconds,
        internal_timings, input_size_bytes, output_size_bytes,
    )
    timings_row["run_id"] = run_id

    append_row_to_csv(results_csv_path, results_row, RESULTS_COLUMNS)
    append_row_to_csv(timings_csv_path, timings_row, TIMINGS_COLUMNS)

    logging.debug(
        "CSV results saved (run_id=%s).\n  results: %s\n  timings: %s",
        run_id, results_csv_path, timings_csv_path,
    )


def save_archive_csvs(
    args,
    run_id: str,
    archive_path: str,
    rel_path: str,
    pipeline: str,
    internal_timings: dict,
    input_size_bytes: int,
    output_size_bytes: int,
    total_external_seconds: float | None = None,
) -> None:
    """Save compression results for a file within an archive to archive CSVs.

    Appends one row to results_archive.csv and one row to timings_archive.csv
    under args.save_results_base_dir (or current directory if not set).
    Both rows record the archive_path and rel_path for file identification.

    Parameters
    ----------
    args : namespace
        CLI arguments; uses save_results_base_dir to find the output directory.
    run_id : str
        Unique run identifier (shared across results and timings rows).
    archive_path : str
        Path to the archive file being processed.
    rel_path : str
        Relative path of the file within the archive.
    pipeline : str
        Pipeline name ('ac' or 'rank').
    internal_timings : dict
        Timing measurements and metrics from the compression pipeline.
    input_size_bytes : int
        Size of input file in bytes.
    output_size_bytes : int
        Size of compressed output in bytes (full archive).
    total_external_seconds : float | None
        Wall-clock time for the entire archive operation (shared across all
        per-file rows in the same run).
    """
    base_dir = Path(getattr(args, "save_results_base_dir", None) or ".")
    results_path = base_dir / "results_archive.csv"
    timings_path = base_dir / "timings_archive.csv"

    results_row = build_results_row(
        args,
        rc=True,
        total_external_seconds=total_external_seconds,
        remove_input_seconds=None,
        internal_timings=internal_timings,
        input_size_bytes=input_size_bytes,
        output_size_bytes=output_size_bytes,
    )
    results_row["run_id"] = run_id
    results_row["archive_path"] = archive_path
    results_row["rel_path"] = rel_path
    results_row["pipeline"] = pipeline

    timings_row = {k: internal_timings.get(k, "") for k in TIMINGS_COLUMNS}
    timings_row["run_id"] = run_id
    timings_row["archive_path"] = archive_path
    timings_row["rel_path"] = rel_path
    timings_row["pipeline"] = pipeline

    append_row_to_csv(results_path, results_row, ARCHIVE_RESULTS_COLUMNS)
    append_row_to_csv(timings_path, timings_row, ARCHIVE_TIMINGS_COLUMNS)

    logging.debug(
        "Archive CSV results saved (run_id=%s, archive=%s, rel_path=%s).\n  results: %s\n  timings: %s",
        run_id, archive_path, rel_path, results_path, timings_path,
    )


# ====================================================
# Display helpers and run summary
# ====================================================

def format_optional_float(
    value: float | None,
    suffix: str = "",
    decimals: int = 6,
) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{decimals}f}{suffix}"


def format_optional_int(value: int | None, suffix: str = "") -> str:
    if value is None:
        return "n/a"
    return f"{value}{suffix}"


def log_final_summary(
    args,
    rc: bool,
    total_external_seconds: float,
    remove_input_seconds: float,
    internal_timings: dict[str, float],
    input_size_bytes: int | None,
    output_size_bytes: int | None,
) -> None:
    mode_label = "compress" if args.compress else "decompress"

    if not rc:
        logging.error(
            "Operation failed.\n"
            "  mode:                  %s\n"
            "  total external time:   %s",
            mode_label,
            format_optional_float(total_external_seconds, " s"),
        )
        return

    input_size_mib = input_size_bytes / (1024 * 1024) if input_size_bytes is not None else None
    output_size_mib = output_size_bytes / (1024 * 1024) if output_size_bytes is not None else None
    core_pipeline_seconds = internal_timings.get("core_pipeline_seconds")
    model_tokenizer_load_seconds = internal_timings.get("model_tokenizer_load_seconds")
    throughput_size_bytes = select_throughput_size_bytes(args, input_size_bytes, output_size_bytes)
    throughput_reference = select_throughput_reference(args)
    throughput_size_mib = (
        throughput_size_bytes / (1024 * 1024) if throughput_size_bytes is not None else None
    )
    total_throughput_mib_s = compute_throughput_mib_s(throughput_size_bytes, total_external_seconds)
    core_throughput_mib_s = compute_throughput_mib_s(throughput_size_bytes, core_pipeline_seconds)

    compression_ratio = None
    space_saving_percent = None
    if (
        args.compress
        and input_size_bytes is not None
        and output_size_bytes is not None
        and input_size_bytes > 0
        and output_size_bytes > 0
    ):
        compression_ratio = input_size_bytes / output_size_bytes
        space_saving_percent = 100.0 * (1.0 - output_size_bytes / input_size_bytes)

    lora_adapter_bytes = internal_timings.get("lora_adapter_bytes") or 0
    payload_only_bytes = (
        output_size_bytes - lora_adapter_bytes
        if output_size_bytes is not None
        else None
    )
    payload_compression_ratio = (
        input_size_bytes / payload_only_bytes
        if (
            lora_adapter_bytes > 0
            and input_size_bytes is not None
            and payload_only_bytes is not None
            and payload_only_bytes > 0
        )
        else None
    )

    if args.compress:
        _lora_lines = ""
        if lora_adapter_bytes > 0:
            _lora_lines = (
                f"\n  lora adapter size:       {lora_adapter_bytes:,} bytes"
                f"\n  payload size (no lora):  {payload_only_bytes:,} bytes"
                f"\n  ratio (no lora):         {format_optional_float(payload_compression_ratio)}"
            )
        logging.info(
            "Compression completed successfully.\n"
            "  input path:              %s\n"
            "  output path:             %s\n"
            "  compressor:              %s\n"
            "  compression level:       %s\n"
            "  quantization:            %s\n"
            "  input size:              %s bytes (%s MiB)\n"
            "  output size:             %s bytes (%s MiB)\n"
            "  compression ratio:       %s\n"
            "  space saving:            %s%s\n"
            "  total external time:     %s\n"
            "  core pipeline time:      %s\n"
            "  model/tokenizer load:    %s\n"
            "  throughput reference:    %s\n"
            "  throughput size:         %s\n"
            "  total throughput:        %s\n"
            "  core throughput:         %s\n"
            "  remove input time:       %s",
            args.input_path,
            args.output_path,
            getattr(args, "compressor", "n/a"),
            getattr(args, "level", "n/a"),
            getattr(args, "quantization", "none"),
            format_optional_int(input_size_bytes),
            format_optional_float(input_size_mib),
            format_optional_int(output_size_bytes),
            format_optional_float(output_size_mib),
            format_optional_float(compression_ratio),
            format_optional_float(space_saving_percent, "%", decimals=2),
            _lora_lines,
            format_optional_float(total_external_seconds, " s"),
            format_optional_float(core_pipeline_seconds, " s"),
            format_optional_float(model_tokenizer_load_seconds, " s"),
            throughput_reference,
            format_optional_float(throughput_size_mib, " MiB"),
            format_optional_float(total_throughput_mib_s, " MiB/s"),
            format_optional_float(core_throughput_mib_s, " MiB/s"),
            format_optional_float(remove_input_seconds, " s"),
        )
    else:
        logging.info(
            "Decompression completed successfully.\n"
            "  input path:              %s\n"
            "  output path:             %s\n"
            "  compressor:              %s\n"
            "  compression level:       %s\n"
            "  compressed size:         %s bytes (%s MiB)\n"
            "  reconstructed size:      %s bytes (%s MiB)\n"
            "  total external time:     %s\n"
            "  core pipeline time:      %s\n"
            "  model/tokenizer load:    %s\n"
            "  throughput reference:    %s\n"
            "  throughput size:         %s\n"
            "  total throughput:        %s\n"
            "  core throughput:         %s\n"
            "  remove input time:       %s",
            args.input_path,
            args.output_path,
            getattr(args, "compressor", "n/a"),
            getattr(args, "level", "n/a"),
            format_optional_int(input_size_bytes),
            format_optional_float(input_size_mib),
            format_optional_int(output_size_bytes),
            format_optional_float(output_size_mib),
            format_optional_float(total_external_seconds, " s"),
            format_optional_float(core_pipeline_seconds, " s"),
            format_optional_float(model_tokenizer_load_seconds, " s"),
            throughput_reference,
            format_optional_float(throughput_size_mib, " MiB"),
            format_optional_float(total_throughput_mib_s, " MiB/s"),
            format_optional_float(core_throughput_mib_s, " MiB/s"),
            format_optional_float(remove_input_seconds, " s"),
        )
