"""cli_validator.py — CLI argument validation for the LLM compression tool."""
from __future__ import annotations

import argparse
import codecs
import mimetypes
import re
import sys
import warnings
from pathlib import Path

import torch


# =============================================================================
# Path and filename helpers
# =============================================================================

def ensure_relative_to_base(
    parser: argparse.ArgumentParser,
    base_path: Path,
    relative_path: str,
    option_name: str,
) -> Path:
    """
    Resolve ``relative_path`` against ``base_path`` and reject directory-traversal.

    Absolute paths and paths that escape ``base_path`` after normalisation are
    rejected via ``parser.error()``.
    """

    user_path = Path(relative_path)

    # Absolute paths bypass the base-directory containment rule and are
    # therefore rejected immediately.
    if user_path.is_absolute():
        parser.error(
            f"The value supplied for '{option_name}' must be a relative path, "
            f"but an absolute path was given: '{relative_path}'. "
            f"Provide a path relative to the base directory instead."
        )

    resolved_base = base_path.resolve()
    resolved_path = (base_path / user_path).resolve()

    # ``Path.relative_to`` raises ``ValueError`` if ``resolved_path`` is not a
    # descendant of ``resolved_base`` after normalisation.
    try:
        resolved_path.relative_to(resolved_base)
    except ValueError:
        parser.error(
            f"The value supplied for '{option_name}' resolves to a location "
            f"outside the permitted base directory '{resolved_base}'. "
            f"Ensure that the path does not contain traversal sequences such "
            f"as '../'."
        )

    return resolved_path


def strip_recognised_extensions(filename: str) -> str:
    """
    Strip contiguous trailing MIME/encoding extensions from a filename.

    Only extensions that Python's ``mimetypes`` module recognises are removed,
    so informational suffixes such as ``.200MB`` are preserved.

    Examples: ``file.tar.gz`` → ``file``, ``english.200MB`` → ``english.200MB``
    """

    current_name = Path(filename).name
    suffixes = Path(current_name).suffixes

    if not suffixes:
        return current_name

    recognised_suffixes = 0

    for suffix in reversed(suffixes):
        mime_type, encoding = mimetypes.guess_type(
            f"placeholder{suffix}",
            strict=False,
        )

        if mime_type is None and encoding is None:
            break

        recognised_suffixes += 1

    if recognised_suffixes == 0:
        return current_name

    trimmed_name = current_name
    for _ in range(recognised_suffixes):
        trimmed_name = Path(trimmed_name).stem

    return trimmed_name


def resolve_existing_log_file_mode(
    parser: argparse.ArgumentParser,
    path: Path,
    overwrite: bool,
    append: bool,
) -> str:
    """
    Return ``'w'`` or ``'a'`` for an existing log file.

    Priority: explicit ``overwrite`` → explicit ``append`` → interactive TTY
    prompt → error (non-interactive with no explicit flag).
    """
    if overwrite:
        return "w"

    if append:
        return "a"

    if sys.stdin.isatty():
        answer = input(
            f"Log file '{path}' already exists.\n"
            f"Overwrite it? [y/N]: "
        ).strip().lower()

        if answer in {"y", "yes"}:
            return "w"

        parser.error(
            f"Log file '{path}' already exists and the overwrite prompt "
            f"was declined by the user. No changes have been made."
        )

    parser.error(
        f"Log file '{path}' already exists and no conflict-resolution "
        f"strategy was specified. Re-run the command with "
        f"'--force-overwrite-logging' to overwrite the file, or "
        f"'--append-logging' to append to it."
    )
    raise SystemExit


# =============================================================================
# Compressor helpers
# =============================================================================

def get_compressor_extension(compressor: str | None) -> str:
    """
    Return the file extension associated with the selected outer compressor.
    Returns "" when compressor is None (no outer compression).
    """
    if compressor is None:
        return ""

    extension_map = {
        "zstd":  ".zst",
        "bzip2": ".bz2",
        "gzip":  ".gz",
        "lzma":  ".xz",
    }

    try:
        return extension_map[compressor]
    except KeyError as exc:
        raise ValueError(f"Unsupported compressor: {compressor}") from exc


def resolve_compression_level(
    parser: argparse.ArgumentParser,
    compressor: str | None,
    level: int | None,
) -> int | None:
    """
    Resolve and validate the compression level for the selected compressor.
    Returns None immediately when compressor is None.
    """
    if compressor is None:
        return None

    if compressor == "zstd":
        default_level = 9
        min_level = 1
        max_level = 22
    elif compressor == "bzip2":
        default_level = 9
        min_level = 1
        max_level = 9
    elif compressor == "gzip":
        default_level = 9
        min_level = 1
        max_level = 9
    elif compressor == "lzma":
        default_level = 9
        min_level = 0
        max_level = 9
    else:
        parser.error(
            f"Unsupported compressor '{compressor}'."
        )

    if level is None:
        return default_level

    if not (min_level <= level <= max_level):
        parser.error(
            f"Invalid compression level {level} for compressor '{compressor}'. "
            f"Valid range is [{min_level}, {max_level}]."
        )

    return level


def build_compressed_output_filename(
    base_name: str,
    compressor: str | None,
    level: int | None,
) -> str:
    """
    Build the final compressed output filename.

    The naming convention is:
    - with level:    <base>.l<level>.llm<extension>
    - without level: <base>.llm<extension>
    """

    extension = get_compressor_extension(compressor)

    if level is None:
        return f"{base_name}.llm{extension}"

    return f"{base_name}.l{level}.llm{extension}"


def strip_recognised_compressed_output_suffixes(filename: str) -> str:
    """
    Strip recognised trailing compressed-output suffixes from a filename.

    Examples
    --------
    - file.l9.llm.zst -> file
    - file.llm.zst    -> file
    - file.l5.llm.bz2 -> file
    """

    name = Path(filename).name

    patterns = [
        # zstd: level-tagged, plain, and multi-compress variant (e.g. .zstd9.llm.zst)
        r"\.l\d+\.llm\.zst$",
        r"\.[^.]+\.llm\.zst$",
        r"\.llm\.zst$",
        # bzip2
        r"\.l\d+\.llm\.bz2$",
        r"\.[^.]+\.llm\.bz2$",
        r"\.llm\.bz2$",
        # gzip
        r"\.l\d+\.llm\.gz$",
        r"\.[^.]+\.llm\.gz$",
        r"\.llm\.gz$",
        # lzma / xz
        r"\.l\d+\.llm\.xz$",
        r"\.[^.]+\.llm\.xz$",
        r"\.llm\.xz$",
        # no outer compressor (bare .llm)
        r"\.llm$",
    ]

    for pattern in patterns:
        stripped = re.sub(pattern, "", name, flags=re.IGNORECASE)
        if stripped != name:
            return stripped

    return strip_recognised_extensions(name)


def infer_compressor_and_level_from_input_path(
    parser: argparse.ArgumentParser,
    input_path: Path,
) -> tuple[str | None, int | None]:
    """
    Infer the outer compressor and optional level from a compressed input file.
    Returns (None, None) for bare .llm files (no outer compressor).

    Supported filename patterns are:
    - <name>.llm
    - <name>.llm.zst
    - <name>.l<level>.llm.zst
    - <name>.llm.bz2
    - <name>.l<level>.llm.bz2

    The compression level, when present in the filename, is treated as
    informational metadata during decompression. It is not required to perform
    the actual decompression step.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Active parser used to report validation errors.
    input_path : Path
        Resolved input file path.

    Returns
    -------
    tuple[str | None, int | None]
        A pair containing:
        - the inferred compressor name ('zstd', 'bzip2', 'gzip', 'lzma') or None for no outer compression
        - the inferred level, or None if no level marker is present

    Raises
    ------
    SystemExit
        Raised indirectly via ``parser.error()`` if the filename does not match
        a supported compressed LLM pattern.
    """

    input_name = input_path.name.lower()

    patterns = [
        (r"^.*\.l(?P<level>\d+)\.llm\.zst$", "zstd"),
        (r"^.*\.llm\.zst$", "zstd"),
        (r"^.*\.l(?P<level>\d+)\.llm\.bz2$", "bzip2"),
        (r"^.*\.llm\.bz2$", "bzip2"),
        (r"^.*\.l(?P<level>\d+)\.llm\.gz$", "gzip"),
        (r"^.*\.llm\.gz$", "gzip"),
        (r"^.*\.l(?P<level>\d+)\.llm\.xz$", "lzma"),
        (r"^.*\.llm\.xz$", "lzma"),
        (r"^.*\.llm$", None),  # no outer compressor
    ]

    for pattern, compressor in patterns:
        match = re.match(pattern, input_name)
        if match is None:
            continue

        if compressor is None:
            return None, None

        level_str = match.groupdict().get("level")
        inferred_level = int(level_str) if level_str is not None else None

        return compressor, inferred_level

    parser.error(
        f"The input file '{input_path.name}' is not a supported compressed LLM "
        f"file. Expected patterns: '<name>.llm', '<name>.llm.zst', "
        f"'<name>.l<N>.llm.zst', '<name>.llm.bz2', '<name>.l<N>.llm.bz2', "
        f"'<name>.llm.gz', '<name>.llm.xz'."
    )
    raise SystemExit


# =============================================================================
# AC-mode argument validation (separate validator, shared helpers)
# =============================================================================

def _validate_args_ac(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
) -> None:
    """
    Validate and resolve args for arithmetic-coding mode (``--ac``).

    Sets the same derived attributes as ``validate_args()`` so that
    ``main.py``, ``save_run_csvs()``, and ``log_final_summary()`` work
    without modification.  Rank-specific fields (mask_ratio, batch_size,
    rank_encoding, etc.) are set to ``None`` so they appear correctly as
    absent in CSV output.
    """
    # Codec
    try:
        codecs.lookup(args.encoding)
    except LookupError:
        parser.error(
            f"The encoding '{args.encoding}' is not recognised by Python's codec registry."
        )

    # Device
    d = args.device
    if d is None or d == "auto":
        if torch.cuda.is_available():
            d = "cuda"
        elif (
            hasattr(torch.backends, "mps")
            and torch.backends.mps.is_built()
            and torch.backends.mps.is_available()
        ):
            d = "mps"
        else:
            d = "cpu"
    resolved_device = d

    # Base directory
    base_dir = Path(args.base_dir).expanduser()
    if not base_dir.exists():
        parser.error(f"The base directory '{base_dir}' does not exist.")
    if not base_dir.is_dir():
        parser.error(f"'{base_dir}' exists but is not a directory.")
    base_dir = base_dir.resolve()

    # Input file
    input_path = ensure_relative_to_base(parser, base_dir, args.input_file, "--input-file")
    if not input_path.exists():
        parser.error(f"Input file '{input_path}' does not exist.")
    if not input_path.is_file():
        parser.error(f"'{input_path}' is not a regular file.")

    # AC decompression requires a .llmac file
    if args.decompress and not input_path.name.lower().endswith(".llmac"):
        parser.error(
            f"AC decompression (--ac -D) requires a .llmac input file; "
            f"got '{input_path.name}'."
        )

    # Warn about rank-specific flags that are meaningless with --ac
    _RANK_ONLY_FLAGS = [
        ("--rank-encoding",  "rank_encoding",  "expgolomb"),
        ("--compressor",     "compressor",      None),
        ("--level",          "level",           None),
        ("--max-rank",       "max_rank",        None),
        ("--rice-k",         "rice_k",          0),
        ("--eg-k",           "eg_k",            0),
        ("--zeta-k",         "zeta_k",          2),
        ("--sc-s",           "sc_s",            None),
        ("--sc-k",           "sc_k",            8),
        ("--sc-c",           "sc_c",            None),
        ("--multi-compress", "multi_compress",  False),
        ("--batch-size",     "batch_size",      32),
        ("-b",               "batch_size",      32),
    ]
    _argv = sys.argv[1:]
    _ignored = [flag for flag, _, _ in _RANK_ONLY_FLAGS if flag in _argv]
    if _ignored:
        import warnings as _w
        _w.warn(
            f"The following flags are ignored when --ac is active "
            f"(they apply only to the rank pipeline): {', '.join(_ignored)}",
            UserWarning,
            stacklevel=2,
        )

    # Compression-mode parameter checks
    if args.compress:
        if args.window_size <= 0:
            parser.error(f"--chunk-size must be > 0, got {args.window_size}.")
        if getattr(args, "ac_total", 1 << 23) < 1:
            parser.error(f"--ac-total must be a positive integer, got {args.ac_total}.")
        context_tokens = getattr(args, "context_tokens", None)
        if context_tokens is not None:
            if any(f in sys.argv for f in ("--mask-ratio", "-p")):
                parser.error("--context-tokens and --mask-ratio are mutually exclusive.")
            if context_tokens < 0:
                parser.error(f"--context-tokens must be >= 0, got {context_tokens}.")
            if context_tokens >= args.window_size:
                parser.error(
                    f"--context-tokens ({context_tokens}) must be < --chunk-size ({args.window_size})."
                )
        else:
            if not (0.0 < args.mask_ratio <= 1.0):
                parser.error(f"--mask-ratio must be in (0, 1], got {args.mask_ratio}.")

    # Output directory
    output_dir = Path(args.output_dir).expanduser()
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        parser.error(f"Could not create output directory '{output_dir}': {exc}.")
    if not output_dir.is_dir():
        parser.error(f"Output path '{output_dir}' exists but is not a directory.")
    output_dir = output_dir.resolve()

    # Output filename
    input_file_path = Path(args.input_file)
    if args.compress:
        base = strip_recognised_extensions(
            (Path(args.output_file).name if args.output_file else input_file_path.name)
        )
        resolved_output_file = f"{base}.llmac"
        output_base_name = base
    else:
        output_base_name = None
        if args.output_file is not None:
            resolved_output_file = args.output_file
        else:
            name = input_file_path.name
            resolved_output_file = (
                name[: -len(".llmac")]
                if name.lower().endswith(".llmac")
                else strip_recognised_extensions(name)
            )

    output_path = ensure_relative_to_base(
        parser, output_dir, resolved_output_file, "--output-file"
    )
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        parser.error(f"Could not create output parent directory: {exc}.")

    if output_path == input_path:
        parser.error("The resolved input and output paths are identical.")
    if output_path.exists() and not output_path.is_file():
        parser.error(f"Output path '{output_path}' exists but is not a regular file.")
    if output_path.exists():
        if args.force_overwrite_output:
            pass
        elif sys.stdin.isatty():
            answer = input(
                f"Output file '{output_path}' already exists.\n"
                f"Overwrite it? [y/N]: "
            ).strip().lower()
            if answer not in {"y", "yes"}:
                parser.error("Aborted: output file exists and overwrite was declined.")
        else:
            parser.error(
                f"Output file '{output_path}' exists. Re-run with "
                f"--force-overwrite-output to overwrite."
            )

    # Log file
    if args.log_file is not None:
        log_path = Path(args.log_file).expanduser()
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            parser.error(f"Could not create log directory '{log_path.parent}': {exc}.")
        if log_path.exists() and not log_path.is_file():
            parser.error(f"Log path '{log_path}' exists but is not a regular file.")
        log_file_mode = (
            resolve_existing_log_file_mode(
                parser, log_path,
                overwrite=args.force_overwrite_logging,
                append=args.append_logging,
            )
            if log_path.exists()
            else "w"
        )
        log_path = log_path.resolve()
    else:
        log_path = None
        log_file_mode = None

    # ---- Atomic namespace update ----------------------------------------- #
    args.base_dir          = str(base_dir)
    args.input_path        = input_path
    args.output_dir        = str(output_dir)
    args.output_file       = resolved_output_file
    args.output_path       = output_path
    args.output_base_name  = output_base_name
    args.log_path          = log_path
    args.log_file_mode     = log_file_mode
    args.device            = resolved_device

    # Null-out rank-specific fields → appear as None/"-" in CSV output
    args.compressor               = None
    args.level                    = None
    args.multi_compress           = False
    args.batch_size               = None
    args.masked_tokens_block_size = None
    args.max_rank                 = None
    args.rank_encoding            = None
    args.masking_strategy         = "ac"


# =============================================================================
# Main argument validation
# =============================================================================

def validate_args(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
) -> None:
    """
    Validate parsed arguments and write derived values back to ``args``.

    Runs six sequential phases — semantic checks, path resolution, output
    conflict handling, compression-parameter validation, log-path resolution,
    and a final atomic namespace update. All writes to ``args`` happen only
    after every check passes.

    Derived attributes added to ``args`` on success
    ------------------------------------------------
    input_path, output_path, output_base_name, log_path, log_file_mode,
    base_dir (str), output_dir (str), device, compressor, level,
    masking_strategy

    In multi-compress mode output_path is None; output files are built
    per-variant inside compress().
    """

    # Arithmetic-coding mode uses a separate, simpler validator.
    if getattr(args, "ac", False):
        _validate_args_ac(parser, args)
        return

    # Resolve encoding aliases before any validation phase.
    if args.rank_encoding == "unary":
        args.rank_encoding = "rice"
        args.rice_k = 0
    elif args.rank_encoding == "gamma":
        args.rank_encoding = "egk"
        args.eg_k = 1

    # -------------------------------------------------------------------------
    # Phase 1: Early semantic validation (no filesystem I/O)
    # -------------------------------------------------------------------------

    # Log conflict-resolution flags are meaningless if no log file has been
    # requested.
    if (args.force_overwrite_logging or args.append_logging) and args.log_file is None:
        parser.error(
            "The flags '--force-overwrite-logging' and '--append-logging' are "
            "only meaningful when a log file is specified via '--log-file'. "
            "Either provide '--log-file' or remove the conflicting flag."
        )

    # In decompression mode, parameters that are stored in the compressed-file
    # header must not be supplied from the command line.
    #
    # Note:
    # This check compares parsed values against parser defaults. As a result,
    # if a user explicitly passes the exact default value, argparse does not
    # expose that distinction here and the option cannot be detected as
    # explicitly supplied. For practical CLI use, this behaviour is acceptable.
    if args.decompress:
        forbidden_flags_map = {
            "--device": "device",
            "-d": "device",
            "--tokenizer-name": "tokenizer_name",
            "--model-name": "model_name",
            "--dtype": "dtype",
            "--quantization": "quantization",
            "-q": "quantization",
            "--chunk-size": "window_size",
            "--windows-size": "window_size",
            "-w": "window_size",
            "--batch-size": "batch_size",
            "-b": "batch_size",
            "--mask-ratio": "mask_ratio",
            "-p": "mask_ratio",
            "--context-tokens": "context_tokens",
            "--compressor": "compressor",
            "--level": "level",
            "--max-rank": "max_rank",
            "--rank-encoding": "rank_encoding",
            "--multi-compress": "multi_compress",
            "--random-access": "random_access",
            "-ra": "random_access",
        }

        used_forbidden_flags = []
        argv_tokens = sys.argv[1:]

        for cli_flag in forbidden_flags_map:
            if cli_flag in argv_tokens:
                used_forbidden_flags.append(cli_flag)

        if used_forbidden_flags:
            parser.error(
                "The following options are not valid in decompression mode (-D): "
                + ", ".join(sorted(set(used_forbidden_flags)))
                + ". In decompression mode, these values are read from the "
                "compressed file header rather than from the command line."
            )

    # Resolve the effective execution device without mutating ``args`` yet.
    resolved_device = args.device

    if args.decompress:
        resolved_device = None
    else:
        if resolved_device is None or resolved_device == "auto":
            if torch.cuda.is_available():
                resolved_device = "cuda"
            elif (
                hasattr(torch.backends, "mps")
                and torch.backends.mps.is_built()
                and torch.backends.mps.is_available()
            ):
                resolved_device = "mps"
            else:
                resolved_device = "cpu"

    # Validate the codec name early so that encoding errors surface before any
    # filesystem work is performed.
    try:
        codecs.lookup(args.encoding)
    except LookupError:
        parser.error(
            f"The encoding '{args.encoding}' is not recognised by Python's codec "
            f"registry. Consult the Python documentation for a list of valid "
            f"standard encoding names."
        )

    # Resolve the outer compressor configuration without mutating ``args`` yet.
    # Per-encoding defaults apply when --compressor is omitted.
    # In decompression mode: inferred later from the input filename.
    if args.compress:
        if getattr(args, "window_start", None) is not None or getattr(args, "window_end", None) is not None:
            print(
                "WARNING: --window-start and --window-end are ignored in compression mode.",
                file=sys.stderr,
            )

        rank_enc = getattr(args, "rank_encoding", "expgolomb")
        sc_k = getattr(args, "sc_k", 8)

        # Validate --sc-k range (can be int or "auto")
        if isinstance(sc_k, int) and sc_k not in range(1, 9):
            parser.error(f"--sc-k must be in {{1..8}}, got {sc_k}.")

        # Validate sc_s + sc_c triplet when all are numeric
        sc_s = getattr(args, "sc_s", None)
        sc_c = getattr(args, "sc_c", None)
        if isinstance(sc_k, int) and isinstance(sc_s, int) and isinstance(sc_c, int):
            if sc_s + sc_c != (1 << sc_k):
                parser.error(
                    f"--sc-s {sc_s} + --sc-c {sc_c} must equal 2^{{--sc-k}} "
                    f"({1 << sc_k}), got {sc_s + sc_c}."
                )
        if isinstance(sc_k, int) and isinstance(sc_s, int) and sc_c is None:
            if not (1 <= sc_s < (1 << sc_k)):
                parser.error(
                    f"--sc-s {sc_s} out of range [1, {(1 << sc_k) - 1}] for --sc-k {sc_k}."
                )
        if isinstance(sc_k, int) and sc_s is None and isinstance(sc_c, int):
            if not (1 <= sc_c < (1 << sc_k)):
                parser.error(
                    f"--sc-c {sc_c} out of range [1, {(1 << sc_k) - 1}] for --sc-k {sc_k}."
                )

        # Determine per-encoding compressor default
        is_byte_level_dense = (rank_enc == "dense" and sc_k == 8)
        warnable_encoding = (rank_enc == "varint") or is_byte_level_dense

        args.compressor_explicitly_none = (args.compressor == "none")

        if args.compressor == "none":
            resolved_compressor = None
            if rank_enc == "varint":
                print(
                    "WARNING: varint without outer compressor is suboptimal; "
                    "consider --compressor zstd.",
                    file=sys.stderr,
                )
            elif is_byte_level_dense:
                print(
                    "WARNING: dense byte-level (k=8) without outer compressor is "
                    "suboptimal; consider --compressor zstd.",
                    file=sys.stderr,
                )
        elif args.compressor is None:
            resolved_compressor = "zstd" if warnable_encoding else None
        else:
            resolved_compressor = args.compressor

        # varint + random_access only works without outer compressor
        if rank_enc == "varint" and getattr(args, "random_access", False) and resolved_compressor is not None:
            print(
                "WARNING: --random-access ignored for --rank-encoding 'varint' "
                "when an outer compressor is active "
                "(seek tables require resolved_compressor=None).",
                file=sys.stderr,
            )
            args.random_access = False

        # NOTE: --multi-compress is intentionally kept even when no single
        # compressor was resolved (e.g. integer coders such as expgolomb): it
        # applies its own fixed set of outer compressors to any rank encoding.
        # It used to be forced to False here, which silently disabled it for
        # every encoding except varint and dense k=8.

        resolved_level = resolve_compression_level(
            parser=parser,
            compressor=resolved_compressor,
            level=args.level,
        )
    else:
        args.compressor_explicitly_none = False
        resolved_compressor = None
        resolved_level = None

    # -------------------------------------------------------------------------
    # Phase 2: Base directory and input file resolution
    # -------------------------------------------------------------------------

    base_dir = Path(args.base_dir).expanduser()

    if not base_dir.exists():
        parser.error(
            f"The base directory '{base_dir}' does not exist. "
            f"Create the directory or supply a valid path via '--base_dir'."
        )

    if not base_dir.is_dir():
        parser.error(
            f"The path '{base_dir}' supplied to '--base_dir' exists but is not "
            f"a directory. Supply a path that refers to a directory."
        )

    # Resolve the base directory before using it as a containment root.
    base_dir = base_dir.resolve()

    input_path = ensure_relative_to_base(
        parser=parser,
        base_path=base_dir,
        relative_path=args.input_file,
        option_name="--input_file",
    )

    if not input_path.exists():
        parser.error(
            f"The input file '{input_path}' does not exist. "
            f"Verify the values supplied to '--base_dir' and '--input_file'."
        )

    if not input_path.is_file():
        parser.error(
            f"The input path '{input_path}' exists but is not a regular file "
            f"(it may be a directory or a special device). "
            f"Supply the path of a regular file via '--input_file'."
        )

    # In decompression mode, infer the outer compressor and optional level from
    # the input filename. The level, if present, is informative only.
    if args.decompress:
        resolved_compressor, resolved_level = infer_compressor_and_level_from_input_path(
            parser=parser,
            input_path=input_path,
        )

        # Validate --window-start / --window-end in decompress mode.
        ws = getattr(args, "window_start", None)
        we = getattr(args, "window_end", None)
        if ws is not None or we is not None:
            # Cannot use with outer compressor
            if resolved_compressor is not None:
                parser.error(
                    "--window-start/--window-end require a file without outer compression "
                    f"(.llm or .llmac). The input file uses compressor '{resolved_compressor}'."
                )
            # Validate non-negative
            if ws is not None and ws < 0:
                parser.error(f"--window-start must be non-negative, got {ws}.")
            if we is not None and we < 0:
                parser.error(f"--window-end must be non-negative, got {we}.")
            # Validate ordering
            if ws is not None and we is not None and ws > we:
                parser.error(
                    f"--window-start ({ws}) must not exceed --window-end ({we})."
                )

    # -------------------------------------------------------------------------
    # Phase 3: Output path resolution
    # -------------------------------------------------------------------------

    # Determine the final output filename without mutating the namespace yet.
    input_file_path = Path(args.input_file)

    if args.compress:
        if args.output_file is None:
            # Preserve informational suffixes such as ``.200MB`` while stripping
            # only recognised trailing extensions from the original input name.
            output_base_name = strip_recognised_extensions(input_file_path.name)
        else:
            # When a custom output filename is supplied, treat it as a base name
            # and remove only recognised trailing extensions before appending the
            # LLM/compressor-specific suffix.
            output_base_name = strip_recognised_extensions(
                Path(args.output_file).name
            )

        if args.multi_compress:
            # Multi-compress: no single output file — just ensure the output
            # directory exists. Output paths are built per-variant in compress().
            output_dir = Path(args.output_dir).expanduser()
            try:
                output_dir.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                parser.error(
                    f"Could not create the output directory '{output_dir}': {exc}."
                )
            if not output_dir.is_dir():
                parser.error(
                    f"The path '{output_dir}' is not a directory."
                )
            output_dir = output_dir.resolve()
            resolved_output_file = None
            output_path = None
        else:
            resolved_output_file = build_compressed_output_filename(
                base_name=output_base_name,
                compressor=resolved_compressor,
                level=resolved_level,
            )

            output_dir = Path(args.output_dir).expanduser()
            try:
                output_dir.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                parser.error(
                    f"Could not create the output directory '{output_dir}': {exc}. "
                    f"Check filesystem permissions and available disk space."
                )
            if not output_dir.is_dir():
                parser.error(
                    f"The output path '{output_dir}' exists but is not a directory. "
                    f"Supply a valid directory path via '--output_dir'."
                )
            output_dir = output_dir.resolve()

            output_path = ensure_relative_to_base(
                parser=parser,
                base_path=output_dir,
                relative_path=resolved_output_file,
                option_name="--output_file",
            )
            try:
                output_path.parent.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                parser.error(
                    f"Could not create the intermediate output directory "
                    f"'{output_path.parent}': {exc}."
                )
            if output_path == input_path:
                parser.error(
                    f"The resolved input path and output path are identical "
                    f"('{input_path}'). The source file must not be overwritten. "
                    f"Specify a different output location via '--output_file' or "
                    f"'--output_dir'."
                )
            if output_path.exists() and not output_path.is_file():
                parser.error(
                    f"The output path '{output_path}' already exists but is not a "
                    f"regular file. Remove the conflicting entry or choose a different "
                    f"output path."
                )
            if output_path.exists():
                if args.force_overwrite_output:
                    pass
                elif sys.stdin.isatty():
                    answer = input(
                        f"Output file '{output_path}' already exists.\n"
                        f"Overwrite it? [y/N]: "
                    ).strip().lower()
                    if answer not in {"y", "yes"}:
                        parser.error(
                            f"Output file '{output_path}' already exists and the "
                            f"overwrite prompt was declined. No changes have been made."
                        )
                else:
                    parser.error(
                        f"Output file '{output_path}' already exists and no "
                        f"conflict-resolution strategy was specified. Re-run with "
                        f"'--force-overwrite-output' to overwrite."
                    )

    else:
        output_base_name = None

        if args.output_file is None:
            # In decompression mode, derive the plain output filename by removing
            # the recognised compressed-output suffix chain.
            resolved_output_file = strip_recognised_compressed_output_suffixes(
                input_file_path.name
            )
        else:
            resolved_output_file = args.output_file

        output_dir = Path(args.output_dir).expanduser()

        try:
            # ``exist_ok=True`` makes directory creation idempotent, while
            # ``parents=True`` allows nested directories to be created in one step.
            output_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            parser.error(
                f"Could not create the output directory '{output_dir}': {exc}. "
                f"Check filesystem permissions and available disk space."
            )

        if not output_dir.is_dir():
            parser.error(
                f"The output path '{output_dir}' exists but is not a directory. "
                f"Supply a valid directory path via '--output_dir'."
            )

        output_dir = output_dir.resolve()

        output_path = ensure_relative_to_base(
            parser=parser,
            base_path=output_dir,
            relative_path=resolved_output_file,
            option_name="--output_file",
        )

        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            parser.error(
                f"Could not create the intermediate output directory "
                f"'{output_path.parent}': {exc}."
            )

        # Prevent accidental in-place transformation of the source file.
        if output_path == input_path:
            parser.error(
                f"The resolved input path and output path are identical "
                f"('{input_path}'). The source file must not be overwritten. "
                f"Specify a different output location via '--output_file' or "
                f"'--output_dir'."
            )

        if output_path.exists() and not output_path.is_file():
            parser.error(
                f"The output path '{output_path}' already exists but is not a "
                f"regular file. Remove the conflicting entry or choose a different "
                f"output path."
            )

        # In decompression mode, the output should represent the reconstructed
        # plain file rather than another compressed artifact. Reject filenames that
        # still look like compressed outputs.
        compressed_like_suffixes = {
            ".zst",
            ".gz",
            ".xz",
            ".bz2",
            ".zip",
            ".llm",
            ".llmz",
        }

        matched_suffixes = [
            suffix for suffix in output_path.suffixes
            if suffix.lower() in compressed_like_suffixes
        ]

        if matched_suffixes:
            parser.error(
                f"The output file '{output_path.name}' is not valid in "
                f"decompression mode (-D) because it still appears to use "
                f"compressed-file extension(s): {', '.join(matched_suffixes)}. "
                f"Choose an output filename for the reconstructed plain file."
            )

        # Output files no longer support append semantics. If the destination
        # already exists, it may be overwritten explicitly via
        # ``--force-overwrite-output`` or confirmed interactively in a TTY.
        if output_path.exists():
            if args.force_overwrite_output:
                pass
            elif sys.stdin.isatty():
                answer = input(
                    f"Output file '{output_path}' already exists.\n"
                    f"Overwrite it? [y/N]: "
                ).strip().lower()

                if answer not in {"y", "yes"}:
                    parser.error(
                        f"Output file '{output_path}' already exists and the overwrite "
                        f"prompt was declined by the user. No changes have been made."
                    )
            else:
                parser.error(
                    f"Output file '{output_path}' already exists and no conflict-resolution "
                    f"strategy was specified. Re-run the command with "
                    f"'--force-overwrite-output' to overwrite the file."
                )


    # -------------------------------------------------------------------------
    # Phase 4: Compression parameter validation
    # -------------------------------------------------------------------------

    if not args.decompress:
        if args.window_size <= 0:
            parser.error(
                f"Selected window size is {args.window_size}, but "
                f"the window size must be greater than 0."
            )

        context_tokens = getattr(args, "context_tokens", None)
        if context_tokens is not None:
            if any(f in sys.argv for f in ("--mask-ratio", "-p")):
                parser.error("--context-tokens and --mask-ratio are mutually exclusive.")
            if context_tokens < 0:
                parser.error(f"--context-tokens must be >= 0, got {context_tokens}.")
            if context_tokens >= args.window_size:
                parser.error(
                    f"--context-tokens ({context_tokens}) must be < --chunk-size ({args.window_size})."
                )
        else:
            if not (0.0 < args.mask_ratio <= 1.0):
                parser.error(
                    f"Selected mask ratio is {args.mask_ratio}, but "
                    f"'--mask_ratio' must be a real value in the range (0, 1]. "
                    f"Examples of valid values are 0.15, 0.5, and 1."
                )

        if not (1 <= args.batch_size):
            parser.error(
                f"Selected batch size is {args.batch_size}, but "
                f"'--batch-size' must be a positive integer."
            )

        if args.masked_tokens_block_size <= 0:
            parser.error(
                f"Selected --masked-tokens-block-size is {args.masked_tokens_block_size}, "
                f"but it must be a positive integer."
            )

        if (
            args.max_rank is not None
            and args.max_rank != "auto"
            and args.max_rank < 0
        ):
            parser.error(
                f"--max-rank must be a positive integer or 'auto', got {args.max_rank}."
            )

    # -------------------------------------------------------------------------
    # Phase 5: Log path resolution (conditional on --log-file)
    # -------------------------------------------------------------------------

    if args.log_file is not None:
        log_path = Path(args.log_file).expanduser()

        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            parser.error(
                f"Could not create the log directory '{log_path.parent}': {exc}. "
                f"Check filesystem permissions."
            )

        if log_path.exists() and not log_path.is_file():
            parser.error(
                f"The log path '{log_path}' already exists but is not a regular "
                f"file. Remove the conflicting entry or choose a different log path."
            )

        if log_path.exists():
            log_file_mode = resolve_existing_log_file_mode(
                parser=parser,
                path=log_path,
                overwrite=args.force_overwrite_logging,
                append=args.append_logging,
            )
        else:
            log_file_mode = "w"

        log_path = log_path.resolve()
    else:
        log_path = None
        log_file_mode = None

    # -------------------------------------------------------------------------
    # Phase 6: Atomic namespace update
    # Write back derived values only after all checks have succeeded.
    # -------------------------------------------------------------------------

    args.base_dir = str(base_dir)
    args.input_path = input_path
    args.output_dir = str(output_dir)
    args.output_file = resolved_output_file
    args.output_path = output_path  # None in multi-compress mode
    args.output_base_name = output_base_name  # None in decompress mode
    args.log_path = log_path
    args.log_file_mode = log_file_mode
    args.device = resolved_device
    args.compressor = resolved_compressor
    args.level = resolved_level
    args.masking_strategy = "suffix"


# Alias for backward compatibility and test access.
_validate_args_main = validate_args
