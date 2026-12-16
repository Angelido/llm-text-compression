import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pytest
import argparse


def _parse_compress(extra_args: list[str]) -> argparse.Namespace:
    """Parse compress-mode args, returning raw namespace without full validation."""
    from config import build_parser
    parser = build_parser()
    base = ["-C", "--input-file", "foo.txt", "--model-name", "m", "--tokenizer-name", "t"]
    return parser.parse_args(base + extra_args)


def _parse_decompress(extra_args: list[str]) -> argparse.Namespace:
    from config import build_parser
    parser = build_parser()
    base = ["-D", "--input-file", "foo.llm", "--model-name", "m"]
    return parser.parse_args(base + extra_args)


def test_random_access_default_false():
    ns = _parse_compress([])
    assert ns.random_access is False


def test_random_access_flag():
    ns = _parse_compress(["--random-access"])
    assert ns.random_access is True


def test_random_access_short_flag():
    ns = _parse_compress(["-ra"])
    assert ns.random_access is True


def test_window_start_default_none():
    ns = _parse_decompress([])
    assert ns.window_start is None


def test_window_end_default_none():
    ns = _parse_decompress([])
    assert ns.window_end is None


def test_window_start_flag():
    ns = _parse_decompress(["--window-start", "3"])
    assert ns.window_start == 3


def test_window_end_flag():
    ns = _parse_decompress(["--window-end", "7"])
    assert ns.window_end == 7


def test_window_start_end_both():
    ns = _parse_decompress(["--window-start", "2", "--window-end", "5"])
    assert ns.window_start == 2
    assert ns.window_end == 5


def test_validate_window_start_greater_than_end_errors(tmp_path, capsys):
    """window_start > window_end should error at validation time."""
    from config import build_parser, _validate_args_main
    import sys as _sys

    # Create a minimal fake .llm file so path exists
    fake = tmp_path / "foo.llm"
    fake.write_bytes(b"fake")
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    parser = build_parser()
    ns = parser.parse_args([
        "-D",
        "--base-dir", str(tmp_path),
        "--input-file", "foo.llm",
        "--output-dir", str(out_dir),
        "--output-file", "dec",
    ])
    ns.window_start = 5
    ns.window_end = 2

    with pytest.raises(SystemExit):
        _validate_args_main(parser, ns)


def test_validate_window_start_negative_errors(tmp_path):
    from config import build_parser, _validate_args_main

    fake = tmp_path / "foo.llm"
    fake.write_bytes(b"fake")
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    parser = build_parser()
    ns = parser.parse_args([
        "-D",
        "--base-dir", str(tmp_path),
        "--input-file", "foo.llm",
        "--output-dir", str(out_dir),
        "--output-file", "dec",
    ])
    ns.window_start = -1
    ns.window_end = None

    with pytest.raises(SystemExit):
        _validate_args_main(parser, ns)


def test_validate_window_with_outer_compressor_errors(tmp_path):
    from config import build_parser, _validate_args_main

    fake = tmp_path / "foo.llm.zst"
    fake.write_bytes(b"fake")
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    parser = build_parser()
    ns = parser.parse_args([
        "-D",
        "--base-dir", str(tmp_path),
        "--input-file", "foo.llm.zst",
        "--output-dir", str(out_dir),
        "--output-file", "dec",
    ])
    ns.window_start = 0
    ns.window_end = 5

    with pytest.raises(SystemExit):
        _validate_args_main(parser, ns)
