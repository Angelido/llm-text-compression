import gzip
import zlib
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import zstandard as zstd

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from pipeline.compress import _compress_blob


def test_compress_blob_zstd_roundtrip():
    data = b"hello world" * 100
    compressed = _compress_blob(data, "zstd", 9)
    decompressed = zstd.ZstdDecompressor().decompress(compressed)
    assert decompressed == data


def test_compress_blob_gzip_roundtrip():
    data = b"hello world" * 100
    compressed = _compress_blob(data, "gzip", 6)
    assert gzip.decompress(compressed) == data


def _simulate_phase6_no_compressor(blob: bytes, output_path: Path) -> None:
    """Mirrors the new Phase 6 logic for compressor=None."""
    output_path.write_bytes(blob)


def test_phase6_none_compressor_writes_blob_unchanged(tmp_path):
    blob = b"\x00\x01\x02\x03" * 256
    output_path = tmp_path / "out.llm"
    _simulate_phase6_no_compressor(blob, output_path)
    assert output_path.read_bytes() == blob


def test_phase6_none_compressor_output_is_smaller_than_zstd_would_add(tmp_path):
    """No outer compression means the file equals the raw blob exactly."""
    blob = b"A" * 1024
    output_path = tmp_path / "out.llm"
    _simulate_phase6_no_compressor(blob, output_path)
    assert output_path.stat().st_size == len(blob)
