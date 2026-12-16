#!/usr/bin/env python3
"""
build_code_corpus.py — Download code corpus from bigcode/the-stack-smol.

Produces a reproducible code benchmark corpus under corpus/code/:

  corpus/code/<lang>/              individual source files  (~--concat-mb per language by default)
  corpus/code/concat/<lang>.txt    small concat slice       (~--concat-mb per language)
  corpus/code/concat/source_code_mixed.txt  all languages mixed  (~--concat-mb × N languages)
  corpus/code/concat/full/<lang>.txt  large concat      (only with --full: ~--full-mb per language)
  corpus/code/concat/source_code_mixed_100Mb.txt  large mixed (only with --full; ~100 MB with 10 languages)
  corpus/code/metadata.json        reproducibility record

Requirements:
  uv add datasets

HuggingFace access:
  The Stack (smol) is gated — accept the terms at:
    https://huggingface.co/datasets/bigcode/the-stack-smol
  then run: hf auth login

Same options as build_structured_corpus.py (--check, --max-chars, --shuffle-buffer,
--allow-generated, --[no-]license-filter, --[no-]ext-filter, --full/--full-mb).
Defaults reproduce the corpus used in the experiments (max 100,000 chars, shuffle
buffer 10,000, no extension filter).

Pin the dataset version with --revision <commit-sha> and report it; it is written
to metadata.json.

  Revision used for the paper (bigcode/the-stack-smol, head as of 2026-11-17):
    4a6938ce94446f324c6629e7de00ac591710044b

Usage:
  uv run corpus/build_code_corpus.py                  # small corpus: 1 MB per language (10 MiB mixed)
  uv run corpus/build_code_corpus.py --full           # + large corpus: 10 MB per language (~100 MB mixed)
  uv run corpus/build_code_corpus.py --langs Python C Go --target-mb 5
  uv run corpus/build_code_corpus.py --skip-existing --concat-mb 1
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
# Language configuration
# The Stack (smol) config names are case-sensitive and must match exactly.
# Run with --list-langs to print all available configs.
# ---------------------------------------------------------------------------

LANGUAGES: dict[str, dict[str, str]] = {
    # key         display name    output dir      file ext   data file in the dataset
    "Python":     {"dir": "python",     "ext": "py",   "file": "data/python/data.json"},
    "C":          {"dir": "c",          "ext": "c",    "file": "data/c/data.json"},
    "C++":        {"dir": "cpp",        "ext": "cpp",  "file": "data/c++/data.json"},
    "C#":         {"dir": "csharp",     "ext": "cs",   "file": "data/c-sharp/data.json"},
    "Java":       {"dir": "java",       "ext": "java", "file": "data/java/data.json"},
    "JavaScript": {"dir": "javascript", "ext": "js",   "file": "data/javascript/data.json"},
    "TypeScript": {"dir": "typescript", "ext": "ts",   "file": "data/typescript/data.json"},
    "Rust":       {"dir": "rust",       "ext": "rs",   "file": "data/rust/data.json"},
    "Shell":      {"dir": "shell",      "ext": "sh",   "file": "data/shell/data.json"},
    "Go":         {"dir": "go",         "ext": "go",   "file": "data/go/data.json"},
}

# ---------------------------------------------------------------------------
# License filter — permissive only, safe for redistribution
# ---------------------------------------------------------------------------

# Canonical SPDX identifiers accepted for corpus redistribution.
# GPL / LGPL / AGPL are excluded (copyleft would propagate to the corpus).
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

# The Stack may store the license as a string or a list of strings.
def _license_ok(sample: dict) -> bool:
    # the-stack-smol stores licenses as a list under "licenses"
    # Fall back to other possible field names from different dataset versions
    raw = (
        sample.get("licenses")
        or sample.get("license")
        or sample.get("max_stars_repo_licenses")
        or []
    )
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
# Quality filters
# ---------------------------------------------------------------------------

MIN_CHARS = 200
MAX_CHARS = 100_000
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


def _is_valid(content: str, max_chars: int = MAX_CHARS, allow_generated: bool = False) -> bool:
    if not (MIN_CHARS <= len(content) <= max_chars):
        return False
    lines = content.splitlines()
    if len(lines) < MIN_LINES:
        return False
    if len(lines) / len(content) < MIN_LINE_DENSITY:
        return False
    # Only inspect the header (first 2000 chars) for auto-gen markers
    if not allow_generated:
        header = content[:2000].lower()
        if any(m in header for m in _AUTO_GEN_MARKERS):
            return False
    return True


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------

def _open_stream(dataset_id: str, lang_file: str, revision: str | None, seed: int, buffer_size: int):
    try:
        from datasets import load_dataset
    except ImportError:
        print("ERROR: 'datasets' not installed. Run: uv add datasets", file=sys.stderr)
        sys.exit(1)
    ds = load_dataset(
        dataset_id,
        data_files=lang_file,
        split="train",
        streaming=True,
        trust_remote_code=False,
        revision=revision,
    )
    # Shuffle within a buffer for variety (streaming cannot do global shuffle)
    return ds.shuffle(seed=seed, buffer_size=buffer_size)


def _hard_exit(code: int) -> None:
    """Flush output and exit immediately.

    Streaming iterators of `datasets` can leave background threads alive that
    keep the interpreter from exiting after the work is done. All output files
    are already closed at this point, so a hard exit is safe.
    """
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


def _check(args) -> int:
    """Try to read one sample from each selected language; report failures."""
    bad = 0
    for name in args.langs:
        cfg = LANGUAGES[name]
        try:
            ds = _open_stream(args.dataset, cfg["file"], args.revision, args.seed, 10)
            sample = next(iter(ds))
            fields = sorted(sample.keys())
            print(f"  OK   {name:12s} {cfg['file']:28s} ext={sample.get('ext')!r} detected={_sample_ext(sample)!r} fields: {', '.join(fields)}")
        except Exception as exc:  # noqa: BLE001
            bad += 1
            print(f"  FAIL {name:12s} {cfg['file']:28s} {exc}", file=sys.stderr)
    return bad


def _collect(
    lang_name: str,
    cfg: dict[str, str],
    args,
    target_bytes: int,
) -> tuple[list[str], int]:
    """Stream per-language file from the dataset, filter, return (contents, files_scanned)."""
    print(f"  Streaming {lang_name} ({cfg['file']})...", flush=True)
    try:
        ds = _open_stream(args.dataset, cfg["file"], args.revision, args.seed, args.shuffle_buffer)
    except Exception as exc:
        print(f"  WARNING: could not load '{lang_name}': {exc}", file=sys.stderr)
        return [], 0

    allowed_exts = {cfg["ext"].lower()}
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
        f"  {lang_name}: {len(collected)} files, {total / MB:.2f} MB"
        f"  (scanned {seen}, skipped {skipped_ext} wrong extension, {skipped_license} non-permissive)",
        flush=True,
    )
    if len(collected) == 0:
        print(f"  WARNING: no valid content found for {lang_name}.", file=sys.stderr)
    return collected, seen


# ---------------------------------------------------------------------------
# Write helpers
# ---------------------------------------------------------------------------

def _write_individual(contents: list[str], lang_dir: Path, ext: str) -> None:
    lang_dir.mkdir(parents=True, exist_ok=True)
    for i, content in enumerate(contents):
        path = lang_dir / f"{i:06d}.{ext}"
        path.write_text(content, encoding="utf-8")


def _build_mixed_archive(
    output_dir: Path,
    corpus_root: Path,
    lang_configs: dict[str, dict[str, str]],
    target_bytes_per_lang: int,
    seed: int,
) -> int:
    """
    Create a flat directory of individual source files for the --archive pipeline.

    Files are sampled from each language directory (up to target_bytes_per_lang)
    and written as  <lang>__<index>.<ext>  to avoid name collisions.

    Returns total bytes written.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    total_written = 0

    for lang_name, cfg in lang_configs.items():
        src_dir = corpus_root / cfg["dir"]
        if not src_dir.exists():
            print(f"  WARNING: {src_dir} not found, skipping {lang_name}", file=sys.stderr)
            continue

        files = sorted(src_dir.iterdir())
        rng.shuffle(files)

        lang_written = 0
        idx = 0
        for src in files:
            if lang_written >= target_bytes_per_lang:
                break
            content = src.read_bytes()
            dst = output_dir / f"{cfg['dir']}__{idx:06d}.{cfg['ext']}"
            dst.write_bytes(content)
            lang_written += len(content)
            idx += 1

        total_written += lang_written
        print(
            f"  {lang_name}: {idx} files, {lang_written / MB:.2f} MB → {output_dir.name}/",
            flush=True,
        )

    return total_written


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


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Download code corpus from The Stack (smol).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"Available languages: {', '.join(LANGUAGES)}",
    )
    p.add_argument(
        "--langs", nargs="+", default=list(LANGUAGES), metavar="LANG",
        help="Languages to download (default: all). Case-sensitive.",
    )
    p.add_argument(
        "--target-mb", type=float, default=None, metavar="N",
        help="Target MB per language for individual files (default: --concat-mb, or --full-mb with --full).",
    )
    p.add_argument(
        "--concat-mb", type=float, default=1.0, metavar="N",
        help="Target MB per language for the small concat slice (default: 1).",
    )
    p.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    p.add_argument(
        "--output-dir", type=Path, default=Path("corpus/code"),
        help="Root output directory (default: corpus/code).",
    )
    p.add_argument(
        "--dataset", default="bigcode/the-stack-smol",
        help="HuggingFace dataset ID (default: bigcode/the-stack-smol).",
    )
    p.add_argument(
        "--revision", default=None, metavar="REV",
        help="Dataset tag/branch/commit to pin (strongly recommended).",
    )
    p.add_argument(
        "--skip-existing", action="store_true",
        help="Skip a language if its output directory already has files.",
    )
    p.add_argument("--full", action="store_true",
                   help="Also download the large corpus: ~--full-mb MB per language, written to concat/full/<lang>.txt and "
                        "to the mixed large file (~100 MB with the 10 default languages). The small corpus "
                        "(first --concat-mb MB per language) is the prefix of the same stream and is unchanged.")
    p.add_argument("--full-mb", type=float, default=10.0, metavar="N",
                   help="With --full: target MB per language (default: 10).")
    p.add_argument(
        "--shuffle-buffer", type=int, default=10_000, metavar="N",
        help="Streaming shuffle buffer size (default: 10000).",
    )
    p.add_argument(
        "--max-chars", type=int, default=MAX_CHARS, metavar="N",
        help=f"Maximum file length in characters (default: {MAX_CHARS}).",
    )
    p.add_argument(
        "--allow-generated", action="store_true",
        help="Do not discard files with auto-generated markers in the header.",
    )
    p.add_argument(
        "--license-filter", action=argparse.BooleanOptionalAction, default=True,
        help="Keep only files with the strict permissive-license list (default: on; "
             "--no-license-filter to skip).",
    )
    p.add_argument(
        "--ext-filter", action=argparse.BooleanOptionalAction, default=False,
        help="Keep only files whose extension is the language's own (default: off, "
             "as in the corpus used in the experiments; --ext-filter to enable).",
    )
    p.add_argument(
        "--check", action="store_true",
        help="Try to read one sample per selected language and exit (no files written).",
    )
    p.add_argument(
        "--list-langs", action="store_true",
        help="Print configured languages and exit.",
    )
    p.add_argument(
        "--archive-mb", type=float, default=1.0, metavar="N",
        help="Target MB per language for the mixed archive dir (default: 1).",
    )
    p.add_argument(
        "--archive-only", action="store_true",
        help="Only (re)build the mixed archive dir; skip downloading.",
    )
    return p


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = _build_parser().parse_args()

    if args.list_langs:
        print("Configured languages:")
        for name, cfg in LANGUAGES.items():
            print(f"  {name:14s} → corpus/code/{cfg['dir']}/  (*.{cfg['ext']})")
        return

    if args.archive_only:
        archive_dir = args.output_dir / "archive"
        archive_bytes = int(args.archive_mb * MB)
        selected_langs = {k: v for k, v in LANGUAGES.items() if k in args.langs}
        print(f"\nBuilding mixed archive → {archive_dir}")
        total = _build_mixed_archive(archive_dir, args.output_dir, selected_langs, archive_bytes, args.seed)
        print(f"Done: {total / MB:.2f} MB total in {archive_dir}")
        return

    # Validate
    unknown = [l for l in args.langs if l not in LANGUAGES]
    if unknown:
        print(f"ERROR: unknown language(s): {', '.join(unknown)}", file=sys.stderr)
        print(f"Valid: {', '.join(LANGUAGES)}", file=sys.stderr)
        sys.exit(1)

    if args.check:
        print(f"Checking {args.dataset} (revision={args.revision or 'HEAD'}):")
        _hard_exit(1 if _check(args) else 0)

    if not args.revision:
        print("WARNING: no --revision given; the dataset version will not be reproducible.",
              file=sys.stderr)

    concat_bytes = int(args.concat_mb * MB)
    full_bytes = int(args.full_mb * MB)
    target_bytes = int(args.target_mb * MB) if args.target_mb is not None else concat_bytes
    if args.full:
        target_bytes = max(target_bytes, full_bytes)

    concat_dir      = args.output_dir / "concat"
    full_concat_dir = args.output_dir / "concat" / "full"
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
        "languages": {},
    }

    # Per-language concat paths, collected for source_code_mixed.txt
    lang_concat_paths: list[Path] = []
    full_by_small: dict[Path, Path] = {}      # small concat -> full concat (only with --full)

    for lang_name in args.langs:
        cfg      = LANGUAGES[lang_name]
        lang_dir = args.output_dir / cfg["dir"]

        print(f"\n[{lang_name}]")

        if args.skip_existing and lang_dir.exists() and any(lang_dir.iterdir()):
            print(f"  Skipping — {lang_dir} already populated.")
            concat_path = concat_dir / f"{cfg['dir']}.txt"
            if concat_path.exists():
                lang_concat_paths.append(concat_path)
                _fp = full_concat_dir / f"{cfg['dir']}.txt"
                if args.full and _fp.exists():
                    full_by_small[concat_path] = _fp
            continue

        contents, scanned = _collect(lang_name, cfg, args, target_bytes)
        if not contents:
            continue

        # Individual source files
        _write_individual(contents, lang_dir, cfg["ext"])
        print(f"  Individual: {lang_dir}/  ({len(contents)} files)", flush=True)

        # Small concat slice (~concat_mb)
        concat_path = concat_dir / f"{cfg['dir']}.txt"
        written_small = _write_concat(contents, concat_path, concat_bytes)
        print(
            f"  Concat:     {concat_path}  ({written_small / MB:.2f} MB)",
            flush=True,
        )
        lang_concat_paths.append(concat_path)

        # Full concat (~target_mb)
        if args.full:
            full_path = full_concat_dir / f"{cfg['dir']}.txt"
            written_full = _write_concat(contents, full_path, full_bytes)
            full_by_small[concat_path] = full_path
            print(
                f"  Full:       {full_path}  ({written_full / MB:.2f} MB)",
                flush=True,
            )

        total_bytes = sum(len(c.encode("utf-8")) for c in contents)
        metadata["languages"][lang_name] = {
            "dir":         cfg["dir"],
            "ext":         cfg["ext"],
            "files":       len(contents),
            "total_bytes": total_bytes,
            "files_scanned": scanned,
        }

    # source_code_mixed.txt — concatenate the small per-language concat files in random order
    if lang_concat_paths:
        rng = random.Random(args.seed)
        shuffled = lang_concat_paths[:]
        rng.shuffle(shuffled)

        mixed_path = concat_dir / "source_code_mixed.txt"
        mixed_target = concat_bytes * len(lang_concat_paths)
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

        # Large mixed file: the per-language full concat files in the SAME random order as the small one
        if args.full:
            if all(p in full_by_small for p in shuffled):
                n_mb = round(args.full_mb * len(shuffled))
                big_path = concat_dir / f"source_code_mixed_{n_mb}Mb.txt"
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

    # Metadata
    meta_path = args.output_dir / "metadata.json"
    if metadata["languages"] or not meta_path.exists():      # --skip-existing without downloads must not wipe the record
        meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Metadata: {meta_path}" + ("" if metadata["languages"] else "  (kept: nothing downloaded in this run)"))

    # Mixed archive dir (~archive_mb per language, flat with lang prefix)
    archive_dir = args.output_dir / "archive"
    archive_bytes = int(args.archive_mb * MB)
    selected_langs = {k: LANGUAGES[k] for k in args.langs if k in LANGUAGES}
    print(f"\nBuilding mixed archive → {archive_dir}")
    archive_total = _build_mixed_archive(archive_dir, args.output_dir, selected_langs, archive_bytes, args.seed)
    print(f"Archive: {archive_total / MB:.2f} MB total")

    n = len(metadata["languages"])
    total_mb = sum(v["total_bytes"] for v in metadata["languages"].values()) / MB
    print(f"\nDone: {n} language(s), {total_mb:.1f} MB total individual files.")


if __name__ == "__main__":
    main()
    _hard_exit(0)
