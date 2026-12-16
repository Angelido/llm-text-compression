"""
config.py — Re-export hub + logging setup.

CLI argument parsing and validation have been moved to focused modules:
  cli_parser.py    — build_parser() + type parsers
  cli_validator.py — validate_args() + path/compressor helpers

Existing callers that do `from config import build_parser, validate_args,
setup_logging` continue to work unchanged.  New code should import directly
from the source module.
"""
from __future__ import annotations

import argparse
import logging
import warnings
from datetime import datetime

from transformers.utils import logging as hf_logging

from cli.parser import build_parser, build_argument_parser, parse_enc_param_argument, parse_max_rank_argument
from cli.validator import (
    validate_args,
    _validate_args_main,
    ensure_relative_to_base,
    strip_recognised_extensions,
    strip_recognised_compressed_output_suffixes,
    resolve_existing_log_file_mode,
    get_compressor_extension,
    resolve_compression_level,
    build_compressed_output_filename,
    infer_compressor_and_level_from_input_path,
)

__all__ = [
    # cli_parser
    "build_parser",
    "build_argument_parser",
    "parse_enc_param_argument",
    "parse_max_rank_argument",
    # cli_validator
    "validate_args",
    "_validate_args_main",
    "ensure_relative_to_base",
    "strip_recognised_extensions",
    "strip_recognised_compressed_output_suffixes",
    "resolve_existing_log_file_mode",
    "get_compressor_extension",
    "resolve_compression_level",
    "build_compressed_output_filename",
    "infer_compressor_and_level_from_input_path",
    # local
    "setup_logging",
]


# =============================================================================
# Logging Initialisation
# =============================================================================

def setup_logging(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
) -> None:
    """
    Configure the root logger from the validated namespace.

    Writes to stderr (StreamHandler) unless ``args.log_path`` is set, in which
    case a FileHandler is used instead. When appending to a non-empty file a
    timestamped session delimiter is written first.
    """

    # Map the user-facing verbosity level to the corresponding logging level.
    if args.verbosity == 2:
        level = logging.DEBUG
    elif args.verbosity == 1:
        level = logging.INFO
    else:
        level = logging.ERROR

    # Reduce noise from common third-party libraries whose debug output would
    # otherwise drown out the application's own log messages.
    third_party_quiet = [
        "httpx",
        "httpcore",
        "urllib3",
        "requests",
        "huggingface_hub",
        "transformers",
        "filelock",
    ]

    for name in third_party_quiet:
        logging.getLogger(name).setLevel(logging.WARNING)

    # Silence non-actionable FutureWarnings from Hugging Face.
    warnings.filterwarnings(
        "ignore",
        category=FutureWarning,
        module=r"huggingface_hub\..*",
    )

    # Reduce Transformers verbosity (hides "special tokens" message).
    hf_logging.set_verbosity_error()

    handlers: list[logging.Handler] = []

    # Use console logging only when no log file has been requested.
    if args.log_path is None:
        handlers.append(logging.StreamHandler())

    # Use file logging when a log path is available.
    if args.log_path is not None:
        path = args.log_path
        file_mode = args.log_file_mode

        # When appending to a non-empty file, insert a clear session delimiter
        # before attaching the handler.
        if file_mode == "a" and path.exists() and path.stat().st_size > 0:
            try:
                with path.open("a", encoding="utf-8") as handle:
                    session_time = datetime.now().isoformat(timespec="seconds")
                    handle.write("\n" + "=" * 80 + "\n")
                    handle.write(f"NEW LOG SESSION — {session_time}\n")
                    handle.write("=" * 80 + "\n\n")
            except OSError as exc:
                parser.error(
                    f"Could not write the session delimiter to the log file "
                    f"'{path}': {exc}."
                )

        try:
            handlers.append(
                logging.FileHandler(path, mode=file_mode, encoding="utf-8")
            )
        except OSError as exc:
            parser.error(
                f"Could not open the log file '{path}' in mode '{file_mode}': "
                f"{exc}. Check that the path is accessible and that sufficient "
                f"permissions are granted."
            )

    # ``force=True`` clears any handlers that may already have been installed
    # by imported libraries, ensuring that this configuration is authoritative.
    logging.basicConfig(
        level=level,
        handlers=handlers,
        force=True,
        format=(
            "Level:    %(levelname)s\n"
            "Time:     %(asctime)s\n"
            "File:     %(filename)s:%(lineno)d\n"
            "Function: %(funcName)s()\n"
            "Message:  %(message)s\n"
            + "-" * 60
        )
    )
