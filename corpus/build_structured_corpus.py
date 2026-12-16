#!/usr/bin/env python3
"""
build_structured_corpus.py — Download a structured-data corpus from bigcode/the-stack (v1.x).

Counterpart of build_code_corpus.py, for structured/serialization formats
(JSON, YAML, XML, CSV, TOML, INI, SQL, Protocol Buffer, HCL, GraphQL by default).
Defaults: ~1 MB per format, only the format's own extensions (e.g. .json for JSON,
.yml/.yaml for YAML), files up to 50,000 chars. Produces under corpus/structured/:

  corpus/structured/<fmt>/              individual files        (~--target-mb per format, default 1)
  corpus/structured/concat/<fmt>.txt    small concat slice      (~--concat-mb per format, default 1)
  corpus/structured/concat/structured_data_mixed.txt  all formats mixed  (~10 MB with the 10 default formats)
  corpus/structured/concat/full/<fmt>.txt  large concat (only with --full: ~--full-mb per format)
  corpus/structured/concat/structured_data_mixed_100Mb.txt  large mixed (only with --full; ~100 MB with 10 formats)
  corpus/structured/archive/            flat dir for --archive pipeline
  corpus/structured/metadata.json       reproducibility record (dataset, revision, seed, filters)

Requirements:
  uv add datasets

HuggingFace access:
  The Stack is gated — accept the terms at:
    https://huggingface.co/datasets/bigcode/the-stack
  then run: hf auth login

IMPORTANT — pin the dataset version:
  Pass --revision <tag-or-commit> and report it in the paper. It is written to
  metadata.json. Without it you get whatever the current head of the repo is.

  Revision used for the paper (bigcode/the-stack, head as of 2026-11-17):
    153f6301d232928d7f90d09b37fceb4fadc2c950

NOTE — data_dir names:
  The Stack v1 stores one directory per language (data/<name>). The names below
  were checked with --check on 2026-11-17 for the 10 default formats (JSON, YAML,
  XML, CSV, TOML, INI, SQL, Protocol Buffer, HCL, GraphQL). The other configured
  formats (JSON5, JSONLD, Thrift, SPARQL, Turtle, SVG) have NOT been checked:
  run --check --formats <FMT> before using them.

Usage:
  uv run corpus/build_structured_corpus.py --list-langs
  uv run corpus/build_structured_corpus.py --check
  uv run corpus/build_structured_corpus.py --revision <REV>          # small corpus: 1 MB per format
  uv run corpus/build_structured_corpus.py --revision <REV> --full   # + large corpus: 10 MB per format (~100 MB mixed)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

MB = 1024 * 1024

# ---------------------------------------------------------------------------
# Format configuration
# key = display name (as in The Stack's programming-languages.json)
# "dir"      output directory name under corpus/structured/
# "ext"      extension used when writing individual files
# "exts"     file extensions accepted from the dataset (the Stack groups e.g. .lock
#            files under JSON); disable with --no-ext-filter
# "data_dir" directory inside the dataset repo (verified with --check for the
#            10 default formats only)
# ---------------------------------------------------------------------------

FORMATS: dict[str, dict] = {
    # Data / serialization
    "JSON":            {"dir": "json",      "ext": "json",    "exts": ["json"],          "data_dir": "data/json"},
    "JSON5":           {"dir": "json5",     "ext": "json5",   "exts": ["json5"],         "data_dir": "data/json5"},
    "JSONLD":          {"dir": "jsonld",    "ext": "jsonld",  "exts": ["jsonld"],        "data_dir": "data/jsonld"},
    "YAML":            {"dir": "yaml",      "ext": "yaml",    "exts": ["yml", "yaml"],   "data_dir": "data/yaml"},
    "XML":             {"dir": "xml",       "ext": "xml",     "exts": ["xml"],           "data_dir": "data/xml"},
    "CSV":             {"dir": "csv",       "ext": "csv",     "exts": ["csv"],           "data_dir": "data/csv"},
    "Protocol Buffer": {"dir": "protobuf",  "ext": "proto",   "exts": ["proto"],         "data_dir": "data/protocol-buffer"},
    "Thrift":          {"dir": "thrift",    "ext": "thrift",  "exts": ["thrift"],        "data_dir": "data/thrift"},
    # Config
    "TOML":            {"dir": "toml",      "ext": "toml",    "exts": ["toml"],          "data_dir": "data/toml"},
    "INI":             {"dir": "ini",       "ext": "ini",     "exts": ["ini"],           "data_dir": "data/ini"},
    "HCL":             {"dir": "hcl",       "ext": "tf",      "exts": ["hcl", "tf"],     "data_dir": "data/hcl"},
    # Query / schema
    "SQL":             {"dir": "sql",       "ext": "sql",     "exts": ["sql"],           "data_dir": "data/sql"},
    "SPARQL":          {"dir": "sparql",    "ext": "rq",      "exts": ["rq", "sparql"],  "data_dir": "data/sparql"},
    "GraphQL":         {"dir": "graphql",   "ext": "graphql", "exts": ["graphql"],       "data_dir": "data/graphql"},
    "Turtle":          {"dir": "turtle",    "ext": "ttl",     "exts": ["ttl"],           "data_dir": "data/turtle"},
    "SVG":             {"dir": "svg",       "ext": "svg",     "exts": ["svg"],           "data_dir": "data/svg"},
}

# Formats selected by default (edit once the final choice is made).
DEFAULT_FORMATS = ["JSON", "YAML", "XML", "CSV", "TOML", "INI", "SQL", "Protocol Buffer", "HCL", "GraphQL"]

# ---------------------------------------------------------------------------
# License filter — permissive only, same list as build_code_corpus.py.
# The Stack v1.1+ already contains only permissive-licensed files; this filter
# narrows them further to the strict list below. Disable with --no-license-filter.
# ---------------------------------------------------------------------------

ALLOWED_LICENSES: set[str] = {
    "mit",
    "apache-2.0",
    "bsd-2-clause",
    "bsd-3-clause",
    "bsd-4-clause",
    "isc",
    "unlicense",
    "0bsd",
    "wtfpl",
    "cc0-1.0",
    "artistic-2.0",
}

# The Stack v1 stores licenses of the repository as lists in these fields.
_LICENSE_FIELDS = (
    "max_stars_repo_licenses",
    "max_issues_repo_licenses",
    "max_forks_repo_licenses",
    "licenses",
    "license",
)


def _license_ok(sample: dict) -> bool:
    raw = []
    for field in _LICENSE_FIELDS:
        raw = sample.get(field)
        if raw:
            break
    if not raw:
        return False   # no license info → skip to be safe
    if isinstance(raw, str):
        raw = [raw]
    return all(str(lic).strip().lower() in ALLOWED_LICENSES for lic in raw if lic)


_PATH_FIELDS = ("max_stars_repo_path", "max_issues_repo_path", "max_forks_repo_path", "path")


def _sample_ext(sample: dict) -> str | None:
    """Lower-case extension without dot, from the 'ext' field or the file path."""
    ext = sample.get("ext")
    if isinstance(ext, str) and ext:
        return ext.lstrip(".").lower()
    for field in _PATH_FIELDS:
        path = sample.get(field)
        if isinstance(path, str) and "." in path.rsplit("/", 1)[-1]:
            return path.rsplit(".", 1)[-1].lower()
    return None


# ---------------------------------------------------------------------------
# Quality filters (defaults mirror build_code_corpus.py, except MAX_CHARS)
# ---------------------------------------------------------------------------

MIN_CHARS = 200
MAX_CHARS = 50_000   # lower than code corpus: structured files are large and 1 MB/format needs variety
MIN_LINES = 5
MIN_LINE_DENSITY = 0.005  # lines / chars — rejects minified one-liners

_AUTO_GEN_MARKERS = [
    "do not edit",
    "don't edit",
    "auto-generated",
    "autogenerated",
    "generated by",
    "this file is generated",
    "machine generated",
    "code generated",
]


def _is_valid(content: str, max_chars: int, allow_generated: bool) -> bool:
    if not (MIN_CHARS <= len(content) <= max_chars):
        return False
    lines = content.splitlines()
    if len(lines) < MIN_LINES:
        return False
    if len(lines) / len(content) < MIN_LINE_DENSITY:
        return False
    if not allow_generated:
        header = content[:2000].lower()
        if any(m in header for m in _AUTO_GEN_MARKERS):
            return False
    return True


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------

def _open_stream(dataset_id: str, data_dir: str, revision: str | None, seed: int, buffer_size: int):
    try:
        from datasets import load_dataset
    except ImportError:
        print("ERROR: 'datasets' not installed. Run: uv add datasets", file=sys.stderr)
        sys.exit(1)
    kwargs = dict(data_dir=data_dir, split="train", streaming=True)
    if revision:
        kwargs["revision"] = revision
    ds = load_dataset(dataset_id, **kwargs)
    return ds.shuffle(seed=seed, buffer_size=buffer_size)


def _check(args) -> int:
    """Try to read one sample from each selected format; report failures."""
    bad = 0
    for name in args.formats:
        cfg = FORMATS[name]
        try:
            ds = _open_stream(args.dataset, cfg["data_dir"], args.revision, args.seed, 10)
            sample = next(iter(ds))
            fields = sorted(sample.keys())
            print(f"  OK   {name:16s} {cfg['data_dir']:28s} ext={sample.get('ext')!r} detected={_sample_ext(sample)!r} fields: {', '.join(fields)}")
        except Exception as exc:  # noqa: BLE001
            bad += 1
            print(f"  FAIL {name:16s} {cfg['data_dir']:28s} {exc}", file=sys.stderr)
    return bad


def _collect(
    name: str,
    cfg: dict[str, str],
    args,
    target_bytes: int,
) -> tuple[list[str], int]:
    """Stream one format from the dataset, filter, return (contents, files_scanned)."""
    print(f"  Streaming {name} ({cfg['data_dir']})...", flush=True)
    try:
        ds = _open_stream(args.dataset, cfg["data_dir"], args.revision, args.seed, args.shuffle_buffer)
    except Exception as exc:  # noqa: BLE001
        print(f"  WARNING: could not load '{name}': {exc}", file=sys.stderr)
        return [], 0

    allowed_exts = {e.lower() for e in cfg["exts"]}
    collected: list[str] = []
    total = seen = skipped_license = skipped_ext = 0
    for sample in ds:
        seen += 1
        if args.ext_filter and _sample_ext(sample) not in allowed_exts:
            skipped_ext += 1
            continue
        if args.license_filter and not _license_ok(sample):
            skipped_license += 1
            continue
        content = sample.get("content") or sample.get("text") or ""
        if not isinstance(content, str) or not _is_valid(content, args.max_chars, args.allow_generated):
            continue
        collected.append(content)
        total += len(content.encode("utf-8"))
        if total >= target_bytes:
            break

    print(
        f"  {name}: {len(collected)} files, {total / MB:.2f} MB"
        f"  (scanned {seen}, skipped {skipped_ext} wrong extension, {skipped_license} non-permissive)",
        flush=True,
    )
    if not collected:
        print(f"  WARNING: no valid content found for {name}.", file=sys.stderr)
    return collected, seen


# ---------------------------------------------------------------------------
# Write helpers
# ---------------------------------------------------------------------------

def _write_individual(contents: list[str], out_dir: Path, ext: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, content in enumerate(contents):
        (out_dir / f"{i:06d}.{ext}").write_text(content, encoding="utf-8")


def _write_concat(contents: list[str], out_path: Path, target_bytes: int) -> int:
    """Write complete files (no partial cuts) until target_bytes is reached."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for content in contents:
            encoded = content.encode("utf-8")
            if written > 0 and written + len(encoded) > target_bytes:
                break
            fh.write(content)
            if not content.endswith("\n"):
                fh.write("\n")
            written += len(encoded)
    return written


def _build_mixed_archive(
    output_dir: Path,
    corpus_root: Path,
    fmt_configs: dict[str, dict[str, str]],
    target_bytes_per_fmt: int,
    seed: int,
) -> int:
    """Flat directory of individual files for the --archive pipeline."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    total_written = 0

    for name, cfg in fmt_configs.items():
        src_dir = corpus_root / cfg["dir"]
        if not src_dir.exists():
            print(f"  WARNING: {src_dir} not found, skipping {name}", file=sys.stderr)
            continue

        files = sorted(src_dir.iterdir())
        rng.shuffle(files)

        written = idx = 0
        for src in files:
            if written >= target_bytes_per_fmt:
                break
            content = src.read_bytes()
            (output_dir / f"{cfg['dir']}__{idx:06d}.{cfg['ext']}").write_bytes(content)
            written += len(content)
            idx += 1

        total_written += written
        print(f"  {name}: {idx} files, {written / MB:.2f} MB → {output_dir.name}/", flush=True)

    return total_written


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _hard_exit(code: int) -> None:
    """Flush output and exit immediately.

    Streaming iterators of `datasets` can leave background threads alive that
    keep the interpreter from exiting after the work is done. All output files
    are already closed at this point, so a hard exit is safe.
    """
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Download a structured-data corpus from The Stack (v1.x).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"Available formats: {', '.join(FORMATS)}",
    )
    p.add_argument("--formats", nargs="+", default=DEFAULT_FORMATS, metavar="FMT",
                   help=f"Formats to download (default: {' '.join(DEFAULT_FORMATS)}). Case-sensitive.")
    p.add_argument("--target-mb", type=float, default=None, metavar="N",
                   help="Target MB per format for individual files (default: --concat-mb, or --full-mb with --full).")
    p.add_argument("--concat-mb", type=float, default=1.0, metavar="N",
                   help="Target MB per format for the small concat slice (default: 1).")
    p.add_argument("--archive-mb", type=float, default=1.0, metavar="N",
                   help="Target MB per format for the mixed archive dir (default: 1).")
    p.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    p.add_argument("--output-dir", type=Path, default=Path("corpus/structured"),
                   help="Root output directory (default: corpus/structured).")
    p.add_argument("--dataset", default="bigcode/the-stack",
                   help="HuggingFace dataset ID (default: bigcode/the-stack).")
    p.add_argument("--revision", default=None, metavar="REV",
                   help="Dataset tag/branch/commit to pin (strongly recommended).")
    p.add_argument("--shuffle-buffer", type=int, default=1000, metavar="N",
                   help="Streaming shuffle buffer size (default: 1000; files can be large).")
    p.add_argument("--max-chars", type=int, default=MAX_CHARS, metavar="N",
                   help=f"Maximum file length in characters (default: {MAX_CHARS}).")
    p.add_argument("--allow-generated", action="store_true",
                   help="Do not discard files with auto-generated markers in the header "
                        "(common for XML/JSON).")
    p.add_argument("--license-filter", action=argparse.BooleanOptionalAction, default=True,
                   help="Keep only files with the strict permissive-license list (default: on; "
                        "--no-license-filter to skip; the Stack is already permissive-only).")
    p.add_argument("--skip-existing", action="store_true",
                   help="Skip a format if its output directory already has files.")
    p.add_argument("--full", action="store_true",
                   help="Also download the large corpus: ~--full-mb MB per format, written to concat/full/<fmt>.txt and "
                        "to the mixed large file (~100 MB with the 10 default formats). The small corpus "
                        "(first --concat-mb MB per format) is the prefix of the same stream and is unchanged.")
    p.add_argument("--full-mb", type=float, default=10.0, metavar="N",
                   help="With --full: target MB per format (default: 10).")
    p.add_argument("--ext-filter", action=argparse.BooleanOptionalAction, default=True,
                   help="Keep only the format's own extensions (default: on; --no-ext-filter "
                        "accepts every extension the Stack groups under a format, e.g. .lock under JSON).")
    p.add_argument("--list-langs", action="store_true",
                   help="Print configured formats and exit.")
    p.add_argument("--check", action="store_true",
                   help="Try to read one sample per selected format and exit (no files written).")
    p.add_argument("--archive-only", action="store_true",
                   help="Only (re)build the mixed archive dir; skip downloading.")
    return p


def main() -> None:
    args = _build_parser().parse_args()

    if args.list_langs:
        print("Configured formats:")
        for name, cfg in FORMATS.items():
            print(f"  {name:16s} → {cfg['data_dir']:28s} → corpus/structured/{cfg['dir']}/  (*.{cfg['ext']})")
        return

    unknown = [f for f in args.formats if f not in FORMATS]
    if unknown:
        print(f"ERROR: unknown format(s): {', '.join(unknown)}", file=sys.stderr)
        print(f"Valid: {', '.join(FORMATS)}", file=sys.stderr)
        sys.exit(1)

    if args.check:
        print(f"Checking {args.dataset} (revision={args.revision or 'HEAD'}):")
        _hard_exit(1 if _check(args) else 0)

    if args.archive_only:
        selected = {k: FORMATS[k] for k in args.formats}
        archive_dir = args.output_dir / "archive"
        total = _build_mixed_archive(archive_dir, args.output_dir, selected, int(args.archive_mb * MB), args.seed)
        print(f"Done: {total / MB:.2f} MB total in {archive_dir}")
        return

    if not args.revision:
        print("WARNING: no --revision given; the dataset version will not be reproducible.",
              file=sys.stderr)

    concat_bytes = int(args.concat_mb * MB)
    full_bytes = int(args.full_mb * MB)
    target_bytes = int(args.target_mb * MB) if args.target_mb is not None else concat_bytes
    if args.full:
        target_bytes = max(target_bytes, full_bytes)
    concat_dir = args.output_dir / "concat"
    full_concat_dir = concat_dir / "full"
    concat_dir.mkdir(parents=True, exist_ok=True)
    if args.full:
        full_concat_dir.mkdir(parents=True, exist_ok=True)

    metadata: dict = {
        "dataset":   args.dataset,
        "revision":  args.revision,
        "seed":      args.seed,
        "created":   datetime.now(timezone.utc).isoformat(),
        "target_mb": target_bytes / MB,
        "concat_mb": args.concat_mb,
        "full":      args.full,
        "full_mb":   args.full_mb if args.full else None,
        "filters": {
            "min_chars":        MIN_CHARS,
            "max_chars":        args.max_chars,
            "min_lines":        MIN_LINES,
            "min_line_density": MIN_LINE_DENSITY,
            "discard_auto_generated": not args.allow_generated,
            "extension_filter": args.ext_filter,
            "license_filter":   args.license_filter,
            "allowed_licenses": sorted(ALLOWED_LICENSES) if args.license_filter else None,
        },
        "formats": {},
    }

    concat_paths: list[Path] = []
    full_by_small: dict[Path, Path] = {}      # small concat -> full concat (only with --full)

    for name in args.formats:
        cfg = FORMATS[name]
        out_dir = args.output_dir / cfg["dir"]
        print(f"\n[{name}]")

        if args.skip_existing and out_dir.exists() and any(out_dir.iterdir()):
            print(f"  Skipping — {out_dir} already populated.")
            cp = concat_dir / f"{cfg['dir']}.txt"
            if cp.exists():
                concat_paths.append(cp)
                _fp = full_concat_dir / f"{cfg['dir']}.txt"
                if args.full and _fp.exists():
                    full_by_small[cp] = _fp
            continue

        contents, scanned = _collect(name, cfg, args, target_bytes)
        if not contents:
            continue

        _write_individual(contents, out_dir, cfg["ext"])
        print(f"  Individual: {out_dir}/  ({len(contents)} files)", flush=True)

        cp = concat_dir / f"{cfg['dir']}.txt"
        written_small = _write_concat(contents, cp, concat_bytes)
        print(f"  Concat:     {cp}  ({written_small / MB:.2f} MB)", flush=True)
        concat_paths.append(cp)

        if args.full:
            fp = full_concat_dir / f"{cfg['dir']}.txt"
            written_full = _write_concat(contents, fp, full_bytes)
            full_by_small[cp] = fp
            print(f"  Full:       {fp}  ({written_full / MB:.2f} MB)", flush=True)

        metadata["formats"][name] = {
            "dir":           cfg["dir"],
            "ext":           cfg["ext"],
            "data_dir":      cfg["data_dir"],
            "exts":          cfg["exts"] if args.ext_filter else None,
            "files":         len(contents),
            "total_bytes":   sum(len(c.encode("utf-8")) for c in contents),
            "files_scanned": scanned,
        }

    # structured_data_mixed.txt — small per-format concat files in random order
    if concat_paths:
        rng = random.Random(args.seed)
        shuffled = concat_paths[:]
        rng.shuffle(shuffled)
        mixed_path = concat_dir / "structured_data_mixed.txt"
        written_mixed = 0
        with mixed_path.open("w", encoding="utf-8") as fh:
            for src in shuffled:
                chunk = src.read_text(encoding="utf-8")
                fh.write(chunk)
                if not chunk.endswith("\n"):
                    fh.write("\n")
                written_mixed += len(chunk.encode("utf-8"))
        print(f"\nMixed:    {mixed_path}  ({written_mixed / MB:.2f} MB)", flush=True)
        metadata["mixed_concat_bytes"] = written_mixed

        # Large mixed file: the per-format full concat files in the SAME random order as the small one
        if args.full:
            if all(p in full_by_small for p in shuffled):
                n_mb = round(args.full_mb * len(shuffled))
                big_path = concat_dir / f"structured_data_mixed_{n_mb}Mb.txt"
                written_big = 0
                with big_path.open("w", encoding="utf-8") as fh:
                    for src in shuffled:
                        chunk = full_by_small[src].read_text(encoding="utf-8")
                        fh.write(chunk)
                        if not chunk.endswith("\n"):
                            fh.write("\n")
                        written_big += len(chunk.encode("utf-8"))
                print(f"Mixed (full): {big_path}  ({written_big / MB:.2f} MB)", flush=True)
                metadata["mixed_full_bytes"] = written_big
            else:
                print("WARNING: some full concat files are missing; large mixed file not written.", file=sys.stderr)

    meta_path = args.output_dir / "metadata.json"
    if metadata["formats"] or not meta_path.exists():      # --skip-existing without downloads must not wipe the record
        meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Metadata: {meta_path}" + ("" if metadata["formats"] else "  (kept: nothing downloaded in this run)"))

    archive_dir = args.output_dir / "archive"
    selected = {k: FORMATS[k] for k in args.formats}
    print(f"\nBuilding mixed archive → {archive_dir}")
    archive_total = _build_mixed_archive(archive_dir, args.output_dir, selected, int(args.archive_mb * MB), args.seed)
    print(f"Archive: {archive_total / MB:.2f} MB total")

    n = len(metadata["formats"])
    total_mb = sum(v["total_bytes"] for v in metadata["formats"].values()) / MB
    print(f"\nDone: {n} format(s), {total_mb:.1f} MB total individual files.")


if __name__ == "__main__":
    main()
    _hard_exit(0)
