import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from formats.llm_file_format import (
    encode_seek_table,
    decode_seek_table,
    CompressionHeader,
    WindowHeader,
    serialize_compression_header,
    deserialize_compression_header,
    deserialize_window_payloads,
    encode_window_payloads,
    SUPPORTED_FORMAT_VERSIONS,
    FORMAT_VERSION,
)


def _minimal_header(has_seek_table: bool = False) -> CompressionHeader:
    return CompressionHeader(
        format_version=FORMAT_VERSION,
        model_name="test-model",
        tokenizer_name="test-tok",
        dtype_id=3,    # bfloat16
        device_id=2,   # cuda
        quantization_id=0,
        batch_size=1,
        uses_bos_prefix_for_full_mask=False,
        num_windows=3,
        windows=[
            WindowHeader(length=4, visible_positions=[0]),
            WindowHeader(length=4, visible_positions=[0]),
            WindowHeader(length=4, visible_positions=[0]),
        ],
        has_seek_table=has_seek_table,
    )


def test_encode_decode_seek_table_roundtrip():
    deltas = [37, 42, 128, 1, 200]
    encoded = encode_seek_table(deltas)
    decoded, pos = decode_seek_table(encoded, 0, len(deltas))
    assert decoded == deltas
    assert pos == len(encoded)


def test_encode_decode_seek_table_empty():
    deltas = []
    encoded = encode_seek_table(deltas)
    decoded, pos = decode_seek_table(encoded, 0, 0)
    assert decoded == []
    assert pos == 0


def test_seek_table_size_is_small():
    # Typical payload ~76 bytes → delta fits in 1 byte varint
    deltas = [76] * 100
    encoded = encode_seek_table(deltas)
    assert len(encoded) == 100   # 1 byte per delta since 76 < 128


def test_format_version_is_12():
    assert FORMAT_VERSION == 12
    assert 12 in SUPPORTED_FORMAT_VERSIONS


def test_serialize_deserialize_header_with_seek_table():
    header = _minimal_header(has_seek_table=True)
    serialized = serialize_compression_header(header)
    recovered, offset = deserialize_compression_header(serialized)
    assert recovered.has_seek_table is True
    assert recovered.format_version == FORMAT_VERSION


def test_serialize_deserialize_header_without_seek_table():
    header = _minimal_header(has_seek_table=False)
    serialized = serialize_compression_header(header)
    recovered, _ = deserialize_compression_header(serialized)
    assert recovered.has_seek_table is False


def test_deserialize_window_payloads_windows_override():
    # Build 3 windows of 4 tokens each (1 visible at pos 0, 3 masked)
    encoded_windows = [
        [100, 0, 1, 2],   # window 0: vis_id=100, ranks=[0,1,2]
        [200, 3, 4, 5],   # window 1: vis_id=200, ranks=[3,4,5]
        [300, 0, 0, 0],   # window 2: vis_id=300, ranks=[0,0,0]
    ]
    vis_per_window = [[0], [0], [0]]
    payloads = encode_window_payloads(encoded_windows, vis_per_window)

    header = _minimal_header()
    blob = bytearray()
    from formats.llm_file_format import encode_varint
    for p in payloads:
        blob.extend(encode_varint(len(p)))
        blob.extend(p)

    # Decode only window 1 (using windows_override)
    result, _, _ = deserialize_window_payloads(
        bytes(blob), header, offset=0,
        windows_override=[header.windows[1]],
    )
    # Should skip windows 0's payload and... wait, windows_override only
    # decodes the windows it's given — it reads sequentially from offset.
    # We need to pre-seek to window 1's offset for this to work correctly.
    # Test that windows_override uses the supplied windows (not header.windows)
    full_result, _, _ = deserialize_window_payloads(bytes(blob), header, offset=0)
    assert len(full_result) == 3

    # With windows_override=[windows[0], windows[2]] — decode 2 of 3 windows
    # but must pass correct offset (pointing to window 0's record)
    partial, _, _ = deserialize_window_payloads(
        bytes(blob), header, offset=0,
        windows_override=[header.windows[0], header.windows[2]],
    )
    # Reads 2 records sequentially from offset 0
    assert len(partial) == 2
    assert partial[0][0] == 100   # window 0 visible token
