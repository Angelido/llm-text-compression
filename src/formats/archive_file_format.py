"""
archive_file_format.py — LLMA multi-file archive binary format.

Layout:
  LLMA_MAGIC (8 bytes)
  varint(len(shared_header_bytes)) + shared_header_bytes
  has_lora: u8  (0 or 1)
  [if has_lora] varint(len(lora_bytes)) + lora_bytes
  varint(file_count)
  [file_count × FileIndexEntry]:
    varint(path_len) + path_bytes (UTF-8)
    varint(original_bytes)
    varint(original_chars)
    varint(num_tokens)
    varint(num_windows)
    uint64 LE (payload_offset — fixed 8 bytes)
  [file_count × file_payload bytes]
  CRC32: 4 bytes LE covering all bytes above
"""
from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass

from formats.llm_file_format import decode_varint, encode_varint

LLMA_MAGIC = b"LLMA\x01\x00\x00\x00"


@dataclass
class FileIndexEntry:
    path: str
    original_bytes: int
    original_chars: int
    num_tokens: int
    num_windows: int
    payload_offset: int = 0  # filled in by serialize_archive


def _encode_entry_without_offset(entry: FileIndexEntry) -> bytes:
    path_b = entry.path.encode("utf-8")
    out = bytearray()
    out += encode_varint(len(path_b))
    out += path_b
    out += encode_varint(entry.original_bytes)
    out += encode_varint(entry.original_chars)
    out += encode_varint(entry.num_tokens)
    out += encode_varint(entry.num_windows)
    return bytes(out)


def serialize_archive(
    shared_header_bytes: bytes,
    lora_bytes: bytes | None,
    entries: list[FileIndexEntry],
    file_payloads: list[bytes],
) -> bytes:
    if len(entries) != len(file_payloads):
        raise ValueError("entries and file_payloads must have the same length")

    blob = bytearray(LLMA_MAGIC)

    # Shared header
    blob += encode_varint(len(shared_header_bytes))
    blob += shared_header_bytes

    # LoRA section
    if lora_bytes is not None:
        blob += b"\x01"
        blob += encode_varint(len(lora_bytes))
        blob += lora_bytes
    else:
        blob += b"\x00"

    # File count
    blob += encode_varint(len(entries))

    # --- Compute index size to determine payload offsets ---
    # Each entry = variable header + 8-byte fixed offset
    entry_headers = [_encode_entry_without_offset(e) for e in entries]
    index_size = sum(len(h) + 8 for h in entry_headers)
    index_start = len(blob)
    payload_base = index_start + index_size

    # Compute cumulative offsets
    offsets: list[int] = []
    cur = payload_base
    for payload in file_payloads:
        offsets.append(cur)
        cur += len(payload)

    # Write index
    for header_bytes, offset in zip(entry_headers, offsets):
        blob += header_bytes
        blob += struct.pack("<Q", offset)

    # Write payloads
    for payload in file_payloads:
        blob += payload

    # CRC32
    crc = zlib.crc32(bytes(blob)) & 0xFFFFFFFF
    blob += struct.pack("<I", crc)

    return bytes(blob)


def deserialize_archive_index(
    data: bytes,
) -> tuple[bytes, bytes | None, list[FileIndexEntry], int]:
    """Return (shared_header_bytes, lora_bytes|None, entries, first_payload_offset)."""
    if data[:8] != LLMA_MAGIC:
        raise ValueError(f"Not an LLMA archive (bad magic): {data[:8]!r}")

    # Verify CRC
    stored_crc = struct.unpack_from("<I", data, len(data) - 4)[0]
    computed = zlib.crc32(data[:-4]) & 0xFFFFFFFF
    if stored_crc != computed:
        raise ValueError(
            f"CRC32 mismatch: stored={stored_crc:#010x} computed={computed:#010x}"
        )

    pos = 8
    # Shared header
    hdr_len, pos = decode_varint(data, pos)
    shared_header_bytes = data[pos : pos + hdr_len]
    pos += hdr_len

    # LoRA
    has_lora = data[pos]
    pos += 1
    lora_bytes: bytes | None = None
    if has_lora:
        lora_len, pos = decode_varint(data, pos)
        lora_bytes = data[pos : pos + lora_len]
        pos += lora_len

    # File count
    file_count, pos = decode_varint(data, pos)

    entries: list[FileIndexEntry] = []
    first_payload_offset = 0
    for i in range(file_count):
        path_len, pos = decode_varint(data, pos)
        path = data[pos : pos + path_len].decode("utf-8")
        pos += path_len
        original_bytes, pos = decode_varint(data, pos)
        original_chars, pos = decode_varint(data, pos)
        num_tokens, pos = decode_varint(data, pos)
        num_windows, pos = decode_varint(data, pos)
        payload_offset = struct.unpack_from("<Q", data, pos)[0]
        pos += 8
        entries.append(FileIndexEntry(
            path=path,
            original_bytes=original_bytes,
            original_chars=original_chars,
            num_tokens=num_tokens,
            num_windows=num_windows,
            payload_offset=payload_offset,
        ))
        if i == 0:
            first_payload_offset = payload_offset

    return shared_header_bytes, lora_bytes, entries, first_payload_offset
