"""
main.py — Entry point for the LLM text compressor / decompressor.

Parses and validates CLI arguments, then delegates to one of four pipeline
functions depending on mode (-C/-D) and pipeline (rank / AC):

  compress()      rank pipeline  compression
  decompress()    rank pipeline  decompression
  ac_compress()   AC pipeline    compression   (--ac flag)
  ac_decompress() AC pipeline    decompression (--ac flag)

After the pipeline returns, this module:
  - optionally removes the input file (--remove-input);
  - records wall-clock and internal timing metrics;
  - appends a run row to results.csv and timings.csv (--save-results);
  - emits a human-readable INFO-level summary.

In --multi-compress mode (rank pipeline only), one CSV row is written per
outer-compressor variant; shared pipeline phases are reported identically
across rows, with per-variant outer-compression time and output size.

Usage
-----
    uv run python src/main.py -C [--ac] --input-file <file> [options]
    uv run python src/main.py -D [--ac] --input-file <compressed-file>
"""
import copy
import logging
import sys
from datetime import datetime
from pathlib import Path

from config import build_parser, setup_logging, validate_args
from pipeline.compress import compress
from pipeline.decompress import decompress
from pipeline.ac_compress import ac_compress
from pipeline.ac_decompress import ac_decompress
from utility import (
    timing_now,
    measure_elapsed_seconds,
    save_run_csvs,
    log_final_summary,
    format_optional_float,
    format_optional_int,
    set_sync_enabled,
)


# ============ Multi-compress summary ============

def _log_multi_compress_summary(
    args,
    rc: bool,
    total_external_seconds: float,
    internal_timings: dict,
    input_size_bytes: int | None,
) -> None:
    if not rc:
        logging.error("Multi-compress operation failed.")
        return

    variant_results = internal_timings.get("outer_compression_per_variant", {})

    lines = [
        "Multi-compress completed.",
        f"  input:                {args.input_path}",
        f"  input size:           {format_optional_int(input_size_bytes)} bytes",
        f"  total external time:  {format_optional_float(total_external_seconds, ' s')}",
        f"  model/tokenizer load: {format_optional_float(internal_timings.get('model_tokenizer_load_seconds'), ' s')}",
        f"  rank inference:       {format_optional_float(internal_timings.get('rank_inference_seconds'), ' s')}",
        "",
        f"  {'Variant':<10}  {'Size (bytes)':>14}  {'Ratio':>8}  {'Time (s)':>10}  Output",
    ]
    for name, vinfo in variant_results.items():
        ratio = (input_size_bytes / vinfo["output_size_bytes"]) if input_size_bytes else 0.0
        lines.append(
            f"  {name:<10}  {vinfo['output_size_bytes']:>14,}  {ratio:>8.3f}x"
            f"  {vinfo['seconds']:>10.4f}  {vinfo['output_path']}"
        )

    logging.info("\n".join(lines))


# ============ Main ============
def main() -> int:
    """
    Run the LLM compression/decompression CLI.

    Returns
    -------
    int
        Process exit code. Zero indicates success.
    """
    
    # Build the argument parser and parse the command-line arguments
    parser = build_parser()
    args = parser.parse_args()

    # ── Archive dispatch (must precede validate_args which rejects dirs) ──
    # Detect directory input (compress archive) or .llma file (decompress/list).
    _is_list = getattr(args, "list_archive", False)
    _input_raw = getattr(args, "input_file", None)
    _base_dir = Path(getattr(args, "base_dir", ".")).expanduser()

    _is_dir_input = False
    _is_archive_input = False
    _resolved_input = None

    if _input_raw is not None:
        _candidate = (
            (_base_dir / _input_raw).resolve()
            if not Path(_input_raw).is_absolute()
            else Path(_input_raw).resolve()
        )
        if _candidate.is_dir():
            _is_dir_input = True
            _resolved_input = _candidate
        elif _candidate.is_file():
            _resolved_input = _candidate
            try:
                from formats.archive_file_format import LLMA_MAGIC
                if _candidate.read_bytes()[:8] == LLMA_MAGIC:
                    _is_archive_input = True
            except OSError:
                pass

    if _is_list or _is_dir_input or _is_archive_input:
        # Resolve log file for archive mode (validate_args is not called here).
        _log_file = getattr(args, "log_file", None)
        if _log_file is not None:
            from cli.validator import resolve_existing_log_file_mode as _rlm
            _lp = Path(_log_file).expanduser()
            try:
                _lp.parent.mkdir(parents=True, exist_ok=True)
            except OSError:
                pass
            if _lp.exists() and not _lp.is_file():
                parser.error(f"Log path '{_lp}' exists but is not a regular file.")
            args.log_file_mode = (
                _rlm(
                    parser, _lp,
                    overwrite=getattr(args, "force_overwrite_logging", False),
                    append=getattr(args, "append_logging", False),
                )
                if _lp.exists()
                else "w"
            )
            args.log_path = _lp.resolve()
        else:
            args.log_path = None
            args.log_file_mode = None
        setup_logging(parser, args)
        if _resolved_input is not None:
            args.input_file = str(_resolved_input)

        _ac_mode = getattr(args, "ac", False)

        if _is_dir_input:
            if not getattr(args, "compress", False):
                print("ERROR: directory input requires -C (compress)", file=sys.stderr)
                return 1
            if getattr(args, "multi_compress", False):
                print(
                    "WARNING: --multi-compress is ignored in archive mode; "
                    "the archive pipeline produces a single .llma output.",
                    file=sys.stderr,
                )
            try:
                if _ac_mode:
                    from archive.ac_compress import ac_compress_archive
                    success, _ = ac_compress_archive(args)
                else:
                    from archive.compress import compress_archive
                    success, _ = compress_archive(args)
            except Exception:
                logging.exception("Archive compression failed with unhandled exception")
                return 1
        else:
            if _is_list and not _is_archive_input:
                print("ERROR: -L requires an existing .llma archive file.", file=sys.stderr)
                return 1
            try:
                if _ac_mode:
                    from archive.ac_decompress import ac_decompress_archive
                    success, _ = ac_decompress_archive(args)
                else:
                    from archive.decompress import decompress_archive
                    success, _ = decompress_archive(args)
            except Exception:
                logging.exception("Archive decompression failed with unhandled exception")
                return 1

        return 0 if success else 1
    # ── End archive dispatch ───────────────────────────────────────────────

    validate_args(parser, args)

    set_sync_enabled(getattr(args, "precise_timing", False))

    # Set up logging based on the parsed arguments
    setup_logging(parser, args)
    
    logging.debug("Command-line arguments parsed successfully.")
    
    logging.debug(
        "Parsed CLI arguments:\n%s",
        "\n".join(f"    {k}: {v}" for k, v in vars(args).items())
        )
    
    mode_name = "compression" if args.compress else "decompression"
    
    external_start = timing_now()
    remove_input_seconds = 0.0
    internal_timings: dict[str, float] = {}
    
    if args.compress:
        if getattr(args, "ac", False):
            logging.debug("Starting AC compression...")
            rc, internal_timings = ac_compress(args)
        else:
            logging.debug("Starting compression process...")
            rc, internal_timings = compress(args)
        if not rc:
            logging.error("Compression failed.")
        else:
            logging.debug("Compression process completed.")

    else:
        if getattr(args, "ac", False):
            logging.debug("Starting AC decompression...")
            rc, internal_timings = ac_decompress(args)
        else:
            logging.debug("Starting decompression process...")
            rc, internal_timings = decompress(args)
        if not rc:
            logging.error("Decompression failed.")
        else:
            logging.debug("Decompression process completed.")

    input_size_bytes_before_remove = (
        args.input_path.stat().st_size
        if args.input_path.exists()
        else None
    )

    multi_compress_mode = getattr(args, "multi_compress", False)

    _dry_run = getattr(args, "dry_run", False)
    output_size_bytes_after_run = (
        None
        if multi_compress_mode or args.output_path is None
        else (
            internal_timings.get("raw_blob_bytes")
            if _dry_run
            else (args.output_path.stat().st_size if args.output_path.exists() else None)
        )
    )
    if _dry_run and rc:
        logging.info("DRY RUN: pipeline completed, output not written to disk.")

    if rc and args.remove_input:
        remove_start = timing_now()
        try:
            args.input_path.unlink()

            remove_input_seconds = measure_elapsed_seconds(remove_start)

            logging.debug(
                "Original input file removed successfully.\n"
                "  removed path: %s",
                args.input_path,
            )

        except OSError as exc:
            logging.exception(
                "The operation completed successfully, but the original input "
                "file could not be removed: %s",
                exc,
            )
            rc = False

    total_external_seconds = measure_elapsed_seconds(external_start)

    if args.save_results:
        if multi_compress_mode and "outer_compression_per_variant" in internal_timings:
            # Save one CSV row per compressor variant.
            variant_results = internal_timings["outer_compression_per_variant"]
            # Shared timings without the nested per-variant dict.
            base_timings = {
                k: v for k, v in internal_timings.items()
                if k != "outer_compression_per_variant"
            }
            top_level_keys = [
                "device_selection_seconds",
                "model_tokenizer_load_seconds",
                "model_move_to_device_seconds",
                "read_input_seconds",
                "tokenization_seconds",
                "windowing_seconds",
                "masking_seconds",
                "rank_inference_seconds",
                "payload_encoding_seconds",
                "header_build_seconds",
                "header_serialization_seconds",
                "binary_blob_build_seconds",
                "outer_compression_seconds",
                "write_output_seconds",
            ]
            for variant_name, vinfo in variant_results.items():
                variant_args = copy.copy(args)
                variant_args.output_path = Path(vinfo["output_path"])
                variant_args.compressor = vinfo["compressor"]
                variant_args.level = vinfo["level"]
                variant_timings = dict(base_timings)
                variant_timings["outer_compression_seconds"] = vinfo["seconds"]
                variant_timings["write_output_seconds"] = 0.0
                variant_timings["total_full_internal_seconds"] = sum(
                    variant_timings.get(k, 0.0) for k in top_level_keys
                )
                variant_timings["core_pipeline_seconds"] = (
                    variant_timings["total_full_internal_seconds"]
                    - variant_timings.get("device_selection_seconds", 0.0)
                    - variant_timings.get("model_tokenizer_load_seconds", 0.0)
                    - variant_timings.get("model_move_to_device_seconds", 0.0)
                )
                save_run_csvs(
                    args=variant_args,
                    rc=rc,
                    total_external_seconds=total_external_seconds,
                    remove_input_seconds=remove_input_seconds,
                    internal_timings=variant_timings,
                    input_size_bytes=input_size_bytes_before_remove,
                    output_size_bytes=vinfo["output_size_bytes"],
                )
        else:
            save_run_csvs(
                args=args,
                rc=rc,
                total_external_seconds=total_external_seconds,
                remove_input_seconds=remove_input_seconds,
                internal_timings=internal_timings,
                input_size_bytes=input_size_bytes_before_remove,
                output_size_bytes=output_size_bytes_after_run,
            )

    if multi_compress_mode:
        _log_multi_compress_summary(
            args=args,
            rc=rc,
            total_external_seconds=total_external_seconds,
            internal_timings=internal_timings,
            input_size_bytes=input_size_bytes_before_remove,
        )
    else:
        log_final_summary(
            args=args,
            rc=rc,
            total_external_seconds=total_external_seconds,
            remove_input_seconds=remove_input_seconds,
            internal_timings=internal_timings,
            input_size_bytes=input_size_bytes_before_remove,
            output_size_bytes=output_size_bytes_after_run,
        )

    return 0 if rc else 1
      
        
if __name__ == "__main__":
    raise SystemExit(main())