import sys, zlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from formats.llm_file_format import (
    encode_varint,
    encode_seek_table,
    decode_seek_table,
    deserialize_compression_header,
    FORMAT_VERSION,
)


def _build_test_blob(payloads: list[bytes], with_seek_table: bool) -> bytes:
    """
    Simulate what compress.py does in Phase 5 — assemble a blob with or
    without a seek table. Tests verify the blob structure directly.
    """
    from formats.llm_file_format import (
        build_compression_header, serialize_compression_header,
    )
    import torch

    # build_compression_header requires real torch.Tensor objects with shape [1, seq_len]
    windows = [torch.zeros(1, 4, dtype=torch.long) for _ in payloads]
    vis_pos = [[0]] * len(payloads)

    header = build_compression_header(
        model_name="m",
        tokenizer_name="t",
        dtype_name="bfloat16",
        device="cpu",
        quantization="none",
        batch_size=1,
        windows=windows,
        visible_positions_per_window=vis_pos,
        uses_bos_prefix_for_full_mask=False,
        has_seek_table=with_seek_table,
    )
    header_bytes = serialize_compression_header(header)

    deltas = [len(encode_varint(len(p))) + len(p) for p in payloads]

    blob = bytearray(header_bytes)
    if with_seek_table:
        blob.extend(encode_seek_table(deltas))
    for p in payloads:
        blob.extend(encode_varint(len(p)))
        blob.extend(p)
    crc = zlib.crc32(bytes(blob)) & 0xFFFFFFFF
    blob.extend(crc.to_bytes(4, "little"))
    return bytes(blob)


def test_blob_without_seek_table_parses():
    payloads = [b"\x01\x02", b"\x03\x04\x05", b"\x06"]
    blob = _build_test_blob(payloads, with_seek_table=False)
    header, offset = deserialize_compression_header(blob)
    assert header.has_seek_table is False
    assert header.format_version == FORMAT_VERSION


def test_blob_with_seek_table_parses():
    payloads = [b"\x01\x02", b"\x03\x04\x05", b"\x06"]
    blob = _build_test_blob(payloads, with_seek_table=True)
    header, offset = deserialize_compression_header(blob)
    assert header.has_seek_table is True
    assert header.format_version == FORMAT_VERSION


def test_seek_table_deltas_match_payloads():
    payloads = [b"\x01\x02", b"\x03\x04\x05", b"\x06"]
    blob = _build_test_blob(payloads, with_seek_table=True)
    header, payload_offset = deserialize_compression_header(blob)
    assert header.has_seek_table

    # Read seek table from blob
    deltas, payload_start = decode_seek_table(blob, payload_offset, len(payloads))

    # Verify each delta = len(varint(len(p))) + len(p)
    expected_deltas = [len(encode_varint(len(p))) + len(p) for p in payloads]
    assert deltas == expected_deltas

    # Verify we can seek to each payload correctly
    for i, (delta, payload) in enumerate(zip(deltas, payloads)):
        offset = payload_start + sum(deltas[:i])
        payload_len, data_start = __import__("formats.llm_file_format", fromlist=["decode_varint"]).decode_varint(blob, offset)
        assert payload_len == len(payload)
        assert blob[data_start:data_start + payload_len] == payload


def test_seek_table_prefix_sum_gives_correct_offsets():
    payloads = [b"a" * 50, b"b" * 75, b"c" * 100]
    blob = _build_test_blob(payloads, with_seek_table=True)
    header, payload_offset = deserialize_compression_header(blob)
    deltas, payload_start = decode_seek_table(blob, payload_offset, len(payloads))

    offsets = [payload_start + sum(deltas[:i]) for i in range(len(payloads))]
    from formats.llm_file_format import decode_varint
    for i, (off, p) in enumerate(zip(offsets, payloads)):
        plen, pstart = decode_varint(blob, off)
        assert plen == len(p)
        assert blob[pstart:pstart + plen] == p
