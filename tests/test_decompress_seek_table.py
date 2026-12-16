import sys, zlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from formats.llm_file_format import (
    encode_varint,
    encode_seek_table,
    decode_seek_table,
    CompressionHeader,
    WindowHeader,
    serialize_compression_header,
    deserialize_compression_header,
    deserialize_window_payloads,
    encode_window_payloads,
    FORMAT_VERSION,
)


def _minimal_header(num_windows: int, with_seek_table: bool = False) -> CompressionHeader:
    """Build a minimal CompressionHeader with `num_windows` windows of length 4."""
    return CompressionHeader(
        format_version=FORMAT_VERSION,
        model_name="m",
        tokenizer_name="t",
        dtype_id=3,       # bfloat16
        device_id=2,      # cuda
        quantization_id=0,
        batch_size=1,
        uses_bos_prefix_for_full_mask=False,
        num_windows=num_windows,
        windows=[WindowHeader(length=4, visible_positions=[0]) for _ in range(num_windows)],
        has_seek_table=with_seek_table,
    )


def _build_rank_blob(payloads: list[bytes], with_seek_table: bool) -> bytes:
    """Build a minimal v7 rank blob (no real tokens, just raw payloads for testing)."""
    num_windows = len(payloads)
    header = _minimal_header(num_windows, with_seek_table=with_seek_table)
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


def test_seek_table_is_read_and_yields_correct_deltas():
    payloads = [b"\x01\x02\x03", b"\x04\x05", b"\x06\x07\x08\x09"]
    blob = _build_rank_blob(payloads, with_seek_table=True)

    header, payload_offset = deserialize_compression_header(blob)
    assert header.has_seek_table

    deltas, payload_start = decode_seek_table(blob, payload_offset, header.num_windows)
    expected = [len(encode_varint(len(p))) + len(p) for p in payloads]
    assert deltas == expected


def test_prefix_sum_offsets_reach_each_payload():
    payloads = [b"A" * 30, b"B" * 50, b"C" * 20]
    blob = _build_rank_blob(payloads, with_seek_table=True)
    header, payload_offset = deserialize_compression_header(blob)
    deltas, payload_start = decode_seek_table(blob, payload_offset, header.num_windows)

    offsets = [payload_start + sum(deltas[:i]) for i in range(len(payloads))]
    from formats.llm_file_format import decode_varint
    for i, (off, p) in enumerate(zip(offsets, payloads)):
        plen, pstart = decode_varint(blob, off)
        assert blob[pstart:pstart + plen] == p


def test_sequential_skip_without_seek_table():
    """Simulate the fallback: skip N records by scanning varint(len)+bytes."""
    payloads = [b"win0data", b"win1data", b"win2data"]
    blob = _build_rank_blob(payloads, with_seek_table=False)
    header, payload_offset = deserialize_compression_header(blob)
    assert not header.has_seek_table

    # Manually skip window 0, then read window 1
    from formats.llm_file_format import decode_varint
    pos = payload_offset
    plen, pos = decode_varint(blob, pos)   # skip window 0
    pos += plen
    plen1, pstart1 = decode_varint(blob, pos)  # window 1 start
    assert blob[pstart1:pstart1 + plen1] == b"win1data"


def test_windows_override_decodes_only_given_windows():
    """deserialize_window_payloads with windows_override decodes only those windows."""
    encoded_windows = [
        [100, 1, 2, 3],
        [200, 4, 5, 6],
        [300, 7, 8, 9],
    ]
    vis_per_window = [[0], [0], [0]]
    payloads = encode_window_payloads(encoded_windows, vis_per_window)

    header = _minimal_header(num_windows=3)

    # Build raw payload section (no seek table)
    payload_blob = bytearray()
    for p in payloads:
        payload_blob.extend(encode_varint(len(p)))
        payload_blob.extend(p)
    blob = bytes(payload_blob)

    # Decode all 3 windows
    all_wins, _, _ = deserialize_window_payloads(blob, header, offset=0)
    assert len(all_wins) == 3
    assert all_wins[1][0] == 200   # visible token at pos 0 of window 1

    # Decode only window 1 and 2 using windows_override
    # Must pre-seek to window 1's start (skip window 0)
    from formats.llm_file_format import decode_varint
    skip_len, skip_end = decode_varint(blob, 0)
    win1_offset = skip_end + skip_len

    partial, _, _ = deserialize_window_payloads(
        blob, header, offset=win1_offset,
        windows_override=[header.windows[1], header.windows[2]],
    )
    assert len(partial) == 2
    assert partial[0][0] == 200
    assert partial[1][0] == 300
