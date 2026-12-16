import sys
from pathlib import Path

import pytest
import zstandard as zstd
import gzip

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from pipeline.decompress import _decompress_blob


def test_decompress_blob_none_compressor_returns_data_unchanged():
    data = b"\xDE\xAD\xBE\xEF" * 64
    result = _decompress_blob(data, None)
    assert result is data  # same object, no copy


def test_decompress_blob_zstd_roundtrip():
    original = b"compress me" * 200
    compressed = zstd.ZstdCompressor(level=9).compress(original)
    result = _decompress_blob(compressed, "zstd")
    assert result == original


def test_decompress_blob_gzip_roundtrip():
    original = b"compress me" * 200
    compressed = gzip.compress(original, compresslevel=6)
    result = _decompress_blob(compressed, "gzip")
    assert result == original


def test_decompress_blob_unknown_compressor_raises():
    with pytest.raises(ValueError, match="Unsupported"):
        _decompress_blob(b"data", "unknown")
