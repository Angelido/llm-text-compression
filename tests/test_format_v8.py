import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from formats.llm_file_format import (
    CompressionHeader, WindowHeader, FORMAT_VERSION, SUPPORTED_FORMAT_VERSIONS,
    serialize_compression_header, deserialize_compression_header,
    recover_compression_metadata, MAGIC,
)


def _minimal_header(enc_param2=0, format_version=None):
    return CompressionHeader(
        format_version=format_version if format_version is not None else FORMAT_VERSION,
        model_name="m", tokenizer_name="t",
        dtype_id=3, device_id=2, quantization_id=0,
        batch_size=1, uses_bos_prefix_for_full_mask=False,
        num_windows=1,
        windows=[WindowHeader(length=3, visible_positions=[0])],
        enc_param2=enc_param2,
    )


def test_format_version_is_12():
    assert FORMAT_VERSION == 12


def test_supported_versions_include_12():
    assert 12 in SUPPORTED_FORMAT_VERSIONS
    assert {4, 5, 6, 7, 8, 9, 10, 11}.issubset(SUPPORTED_FORMAT_VERSIONS)


def test_compression_header_has_enc_param2():
    h = _minimal_header(enc_param2=4)
    assert h.enc_param2 == 4


def test_enc_param2_default_is_zero():
    h = _minimal_header()
    assert h.enc_param2 == 0


def test_enc_param2_roundtrip():
    h = _minimal_header(enc_param2=4)
    data = serialize_compression_header(h)
    h2, _ = deserialize_compression_header(data)
    assert h2.enc_param2 == 4


def test_enc_param2_zero_roundtrip():
    h = _minimal_header(enc_param2=0)
    data = serialize_compression_header(h)
    h2, _ = deserialize_compression_header(data)
    assert h2.enc_param2 == 0


def test_v7_binary_reads_enc_param2_as_zero():
    # Build a v7-like binary: serialize v8 header with enc_param2=5, patch
    # format_version byte to 7, then strip the last byte (enc_param2).
    h = _minimal_header(enc_param2=5)
    data = bytearray(serialize_compression_header(h))
    # format_version is at offset len(MAGIC) = 4
    data[len(MAGIC)] = 7
    data = data[:-1]   # remove enc_param2 byte
    h2, _ = deserialize_compression_header(bytes(data))
    assert h2.enc_param2 == 0


def test_recover_metadata_includes_enc_param2():
    h = _minimal_header(enc_param2=3)
    data = serialize_compression_header(h)
    h2, _ = deserialize_compression_header(data)
    meta = recover_compression_metadata(h2)
    assert "enc_param2" in meta
    assert meta["enc_param2"] == 3
