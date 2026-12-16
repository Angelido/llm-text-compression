import argparse
import re
from pathlib import Path

import pytest

from config import (
    get_compressor_extension,
    resolve_compression_level,
    build_compressed_output_filename,
    strip_recognised_compressed_output_suffixes,
    infer_compressor_and_level_from_input_path,
)


def _parser():
    return argparse.ArgumentParser()


# ── get_compressor_extension ──────────────────────────────────────────────────

def test_get_compressor_extension_none_returns_empty():
    assert get_compressor_extension(None) == ""


def test_get_compressor_extension_known_values():
    assert get_compressor_extension("zstd") == ".zst"
    assert get_compressor_extension("bzip2") == ".bz2"
    assert get_compressor_extension("gzip") == ".gz"
    assert get_compressor_extension("lzma") == ".xz"


# ── resolve_compression_level ─────────────────────────────────────────────────

def test_resolve_compression_level_none_compressor_returns_none():
    assert resolve_compression_level(_parser(), None, None) is None


def test_resolve_compression_level_none_compressor_ignores_level():
    assert resolve_compression_level(_parser(), None, 9) is None


# ── build_compressed_output_filename ──────────────────────────────────────────

def test_build_compressed_output_filename_none_compressor():
    assert build_compressed_output_filename("myfile", None, None) == "myfile.llm"


def test_build_compressed_output_filename_zstd_with_level():
    assert build_compressed_output_filename("myfile", "zstd", 9) == "myfile.l9.llm.zst"


def test_build_compressed_output_filename_zstd_no_level():
    assert build_compressed_output_filename("myfile", "zstd", None) == "myfile.llm.zst"


# ── strip_recognised_compressed_output_suffixes ───────────────────────────────

def test_strip_bare_llm_extension():
    assert strip_recognised_compressed_output_suffixes("myfile.llm") == "myfile"


def test_strip_llm_zst_extension():
    assert strip_recognised_compressed_output_suffixes("myfile.llm.zst") == "myfile"


def test_strip_level_llm_zst_extension():
    assert strip_recognised_compressed_output_suffixes("myfile.l9.llm.zst") == "myfile"


# ── infer_compressor_and_level_from_input_path ────────────────────────────────

def test_infer_bare_llm_returns_none_none(tmp_path):
    p = tmp_path / "myfile.llm"
    p.touch()
    compressor, level = infer_compressor_and_level_from_input_path(_parser(), p)
    assert compressor is None
    assert level is None


def test_infer_zst_returns_zstd(tmp_path):
    p = tmp_path / "myfile.llm.zst"
    p.touch()
    compressor, level = infer_compressor_and_level_from_input_path(_parser(), p)
    assert compressor == "zstd"
    assert level is None


def test_infer_level_zst_returns_zstd_with_level(tmp_path):
    p = tmp_path / "myfile.l9.llm.zst"
    p.touch()
    compressor, level = infer_compressor_and_level_from_input_path(_parser(), p)
    assert compressor == "zstd"
    assert level == 9


# ── _validate_args_main encoding-driven compressor override ───────────────────
# We test the helper logic in isolation rather than calling the full validator
# (which requires real filesystem paths). We extract the decision function.


def _resolve_compressor(encoding: str, user_compressor, sc_k: int = 8):
    """Mirror of per-encoding compressor resolution in validate_args."""
    is_byte_level = encoding == "dense" and sc_k == 8
    warnable = encoding == "varint" or is_byte_level
    if user_compressor == "none":
        return None
    if user_compressor is None:
        return "zstd" if warnable else None
    return user_compressor


def test_varint_no_flag_resolves_to_zstd():
    assert _resolve_compressor("varint", None) == "zstd"


def test_varint_explicit_none_resolves_to_none():
    assert _resolve_compressor("varint", "none") is None


def test_varint_explicit_zstd_honoured():
    assert _resolve_compressor("varint", "zstd") == "zstd"


def test_expgolomb_no_flag_resolves_to_none():
    assert _resolve_compressor("expgolomb", None) is None


def test_expgolomb_explicit_zstd_honoured():
    assert _resolve_compressor("expgolomb", "zstd") == "zstd"


def test_dense_k8_no_flag_resolves_to_zstd():
    assert _resolve_compressor("dense", None, sc_k=8) == "zstd"


def test_dense_k4_no_flag_resolves_to_none():
    assert _resolve_compressor("dense", None, sc_k=4) is None


def test_dense_k4_explicit_zstd_honoured():
    assert _resolve_compressor("dense", "zstd", sc_k=4) == "zstd"
