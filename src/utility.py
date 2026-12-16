"""
utility.py — Re-export hub.

All logic has been moved to focused modules:
  model_utils.py  — device selection, model loading, timing
  lora_utils.py   — LoRA training, serialization, loading
  csv_logging.py  — CSV schema, row building, file writing, run summary

Existing callers that do `from utility import X` continue to work unchanged.
New code should import directly from the source module.
"""
from __future__ import annotations

import logging

import torch

from utils.model_utils import (
    apply_model_optimizations,
    get_bos_token_id,
    measure_elapsed_seconds,
    select_device,
    select_tokenizer_and_model,
    set_sync_enabled,
    synchronize_device_if_needed,
    timing_now,
)
from utils.lora_utils import (
    _lora_mode,
    _resolve_lora_train_text,
    load_lora_adapter,
    prepare_lora,
    serialize_lora_adapter,
    train_lora_adapter,
)
from utils.csv_logging import (
    ARCHIVE_RESULTS_COLUMNS,
    ARCHIVE_TIMINGS_COLUMNS,
    RESULTS_COLUMNS,
    TIMINGS_COLUMNS,
    append_row_to_csv,
    build_results_row,
    build_timings_row,
    compute_throughput_mib_s,
    format_optional_float,
    format_optional_int,
    log_final_summary,
    save_archive_csvs,
    save_run_csvs,
    select_throughput_reference,
    select_throughput_size_bytes,
)

__all__ = [
    # model_utils
    "apply_model_optimizations",
    "get_bos_token_id",
    "measure_elapsed_seconds",
    "select_device",
    "select_tokenizer_and_model",
    "set_sync_enabled",
    "synchronize_device_if_needed",
    "timing_now",
    # lora_utils
    "_lora_mode",
    "_resolve_lora_train_text",
    "load_lora_adapter",
    "prepare_lora",
    "serialize_lora_adapter",
    "train_lora_adapter",
    # csv_logging
    "ARCHIVE_RESULTS_COLUMNS",
    "ARCHIVE_TIMINGS_COLUMNS",
    "RESULTS_COLUMNS",
    "TIMINGS_COLUMNS",
    "append_row_to_csv",
    "build_results_row",
    "build_timings_row",
    "compute_throughput_mib_s",
    "format_optional_float",
    "format_optional_int",
    "log_final_summary",
    "save_archive_csvs",
    "save_run_csvs",
    "select_throughput_reference",
    "select_throughput_size_bytes",
    # local
    "debug_print_windows",
]


def debug_print_windows(
    windows: list[torch.Tensor],
    tokenizer,
) -> None:
    for idx, window in enumerate(windows):
        token_ids = window[0].tolist()
        lines = [f"Window {idx} (len={len(token_ids)}):"]
        for pos, tid in enumerate(token_ids):
            raw_tok = tokenizer.convert_ids_to_tokens([tid])[0]
            decoded_tok = tokenizer.decode([tid])
            lines.append(
                f"  [{pos:3d}] id={tid:<6d} raw={raw_tok:<12} decoded={repr(decoded_tok)}"
            )
        logging.debug("\n".join(lines))
