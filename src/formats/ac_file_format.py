"""
ac_file_format.py — Binary format for arithmetic-coding LLM compression.

Binary layout (version 2)
--------------------------
Offset  Size    Field
------  ------  -----
0       8       MAGIC — b"LLMAC\\x02\\x00\\x00"
8       varint  header_len — byte-length of the JSON header
vary    vary    header_json — UTF-8 JSON with metadata (see ACHeader)
vary    varint  num_windows
vary    ×n      Per-window record:
                  context_count   varint — raw tokens stored before AC stream
                  context_ids     context_count × varint
                  num_tokens      varint — tokens AC-encoded in this window
                  ac_len          varint — byte count of the range-coder bitstream
                  ac_bytes        ac_len bytes
-4      4       CRC32 of all preceding bytes (little-endian uint32)

Binary layout (version 3, has_seek_table=True)
-----------------------------------------------
Offset  Size    Field
------  ------  -----
0       8       MAGIC — b"LLMAC\\x03\\x00\\x00"
8       varint  header_len
vary    vary    header_json  (includes "has_seek_table": true)
vary    varint  num_windows
vary    ×n      seek_table: varint byte-size of each window record
vary    ×n      Per-window record (same layout as v2)
-4      4       CRC32 of all preceding bytes (little-endian uint32)

JSON header fields
------------------
    model_name       str   — HuggingFace model ID or local path
    tokenizer_name   str   — HuggingFace tokenizer ID or local path
    dtype            str   — "float32" / "bfloat16" / "float16"
    quantization     str   — "none" / "4bit" / "8bit" / "awq" / "gptq"
    window_size      int   — max tokens per window
    num_tokens_total int   — total tokens in the original sequence
    mask_ratio       float — fraction of tokens AC-encoded (1.0 = all)
    ac_total         int   — probability total used by range coder (2^23)
    trust_remote_code bool
    batch_size       int   — windows per forward-pass batch; must be the same
                             at compress and decompress time so that both sides
                             dispatch identical CUDA kernels (default 1)
    has_seek_table   bool  — (v3 only) whether a seek table is present

Version history
---------------
v1 (LLMAC\\x01): no context_count per window; mask_ratio always 1.0 (implicit)
v2 (LLMAC\\x02): adds context_count + context_ids per window; mask_ratio in header
                 batch_size added as optional JSON field (default 1 when absent)
v3 (LLMAC\\x03): adds seek table for O(1) window seeks
"""

from __future__ import annotations

import json
import zlib
from dataclasses import dataclass, field

from formats.llm_file_format import decode_varint, encode_varint
from coders.range_coder import DEFAULT_TOTAL

MAGIC_V2: bytes = b"LLMAC\x02\x00\x00"
MAGIC_V3: bytes = b"LLMAC\x03\x00\x00"
MAGIC_V4: bytes = b"LLMAC\x04\x00\x00"
MAGIC: bytes = MAGIC_V2          # default for files without seek table
MAGIC_LEN: int = len(MAGIC_V2)   # 8


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class ACHeader:
    model_name: str
    tokenizer_name: str
    dtype: str = "bfloat16"
    quantization: str = "none"
    window_size: int = 512
    num_tokens_total: int = 0
    mask_ratio: float = 1.0
    ac_total: int = DEFAULT_TOTAL
    trust_remote_code: bool = False
    batch_size: int = 1    # windows per forward-pass batch (must match at decompress)
    coder_type: str = "range"  # "range" or "rans"
    has_seek_table: bool = False  # whether a seek table is present (v3 only)
    lora_bytes: bytes | None = None  # zstd-compressed zip of adapter (v4+)
    uses_kv_cache: bool = False  # symmetric KV-cache pipeline


@dataclass
class ACWindowData:
    num_tokens: int                    # AC-encoded tokens in this window
    ac_bytes: bytes = field(default_factory=bytes)
    context_token_ids: list[int] = field(default_factory=list)  # stored raw


# ---------------------------------------------------------------------------
# Record helpers
# ---------------------------------------------------------------------------

def _serialize_ac_window_record(win: ACWindowData) -> bytes:
    """Serialize one AC window record to bytes (no outer length prefix)."""
    r = bytearray()
    r.extend(encode_varint(len(win.context_token_ids)))
    for tid in win.context_token_ids:
        r.extend(encode_varint(tid))
    r.extend(encode_varint(win.num_tokens))
    r.extend(encode_varint(len(win.ac_bytes)))
    r.extend(win.ac_bytes)
    return bytes(r)


def _parse_ac_record(data: bytes | bytearray, pos: int) -> tuple[ACWindowData, int]:
    """Parse one AC window record starting at pos. Returns (window_data, new_pos)."""
    context_count, pos = decode_varint(data, pos)
    context_ids: list[int] = []
    for _ in range(context_count):
        tid, pos = decode_varint(data, pos)
        context_ids.append(tid)
    num_tokens, pos = decode_varint(data, pos)
    ac_len, pos = decode_varint(data, pos)
    ac_bytes = bytes(data[pos:pos + ac_len])
    pos += ac_len
    return ACWindowData(
        num_tokens=num_tokens,
        ac_bytes=ac_bytes,
        context_token_ids=context_ids,
    ), pos


def _skip_ac_record(data: bytes | bytearray, pos: int) -> int:
    """Parse and discard one AC window record. Returns new pos."""
    _, pos = _parse_ac_record(data, pos)
    return pos


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------

def serialize_ac_file(header: ACHeader, windows: list[ACWindowData]) -> tuple[bytes, int]:
    """
    Encode an AC-compressed file to bytes.

    Parameters
    ----------
    header:
        Metadata for the compressed file.
    windows:
        One entry per window.  Each entry contains the raw context token IDs
        (may be empty when mask_ratio=1.0), the number of AC-encoded tokens,
        and the range-coder bitstream.

    Returns
    -------
    tuple[bytes, int]
        ``(blob, header_end_offset)`` — the complete binary file (including
        CRC32 trailer) and the byte offset where window records begin (i.e.
        the number of header bytes including magic, JSON, optional LoRA
        section, num_windows varint, and optional seek table).
    """
    buf = bytearray()

    # Magic: v4 for LoRA files, v3 for seek-table files, v2 otherwise
    if header.lora_bytes is not None:
        buf.extend(MAGIC_V4)
    elif header.has_seek_table:
        buf.extend(MAGIC_V3)
    else:
        buf.extend(MAGIC_V2)

    # JSON header
    header_dict = {
        "model_name":        header.model_name,
        "tokenizer_name":    header.tokenizer_name,
        "dtype":             header.dtype,
        "quantization":      header.quantization,
        "window_size":       header.window_size,
        "num_tokens_total":  header.num_tokens_total,
        "mask_ratio":        header.mask_ratio,
        "ac_total":          header.ac_total,
        "trust_remote_code": header.trust_remote_code,
        "batch_size":        header.batch_size,
        "coder_type":        header.coder_type,
    }
    if header.has_seek_table:
        header_dict["has_seek_table"] = True
    if header.lora_bytes is not None:
        header_dict["has_lora"] = True
    if header.uses_kv_cache:
        header_dict["uses_kv_cache"] = True
    header_json = json.dumps(header_dict, separators=(",", ":")).encode("utf-8")
    buf.extend(encode_varint(len(header_json)))
    buf.extend(header_json)

    # LoRA binary section (v4+): varint(len) + bytes, placed before num_windows
    if header.lora_bytes is not None:
        buf.extend(encode_varint(len(header.lora_bytes)))
        buf.extend(header.lora_bytes)

    # Number of windows
    buf.extend(encode_varint(len(windows)))

    if header.has_seek_table:
        # Pre-serialize all records to compute deltas
        records = [_serialize_ac_window_record(win) for win in windows]
        # Write seek table: N varint deltas (byte size of each record)
        for record in records:
            buf.extend(encode_varint(len(record)))
        header_end_offset = len(buf)
        # Write records
        for record in records:
            buf.extend(record)
    else:
        header_end_offset = len(buf)
        for win in windows:
            buf.extend(_serialize_ac_window_record(win))

    # CRC32 trailer
    crc = zlib.crc32(bytes(buf)) & 0xFFFFFFFF
    buf.extend(crc.to_bytes(4, "little"))

    return bytes(buf), header_end_offset


# ---------------------------------------------------------------------------
# Deserialization
# ---------------------------------------------------------------------------

def deserialize_ac_file(
    data: bytes | bytearray,
    window_start: int = 0,
    window_end: int | None = None,
) -> tuple[ACHeader, list[ACWindowData]]:
    """
    Decode an AC-compressed file from bytes.

    Parameters
    ----------
    data : bytes | bytearray
        Raw bytes of the .llmac file (version 2 or 3).
    window_start : int
        First window to return (0-based, inclusive).
    window_end : int | None
        Last window to return (inclusive). None = last window.

    Raises
    ------
    ValueError
        If the magic bytes are invalid or the CRC32 check fails.
    """
    pos = 0

    # Magic — accept v2, v3, v4
    raw_magic = bytes(data[:MAGIC_LEN])
    if raw_magic == MAGIC_V2:
        file_version = 2
    elif raw_magic == MAGIC_V3:
        file_version = 3
    elif raw_magic == MAGIC_V4:
        file_version = 4
    else:
        raise ValueError(
            f"Invalid AC file magic. Expected {MAGIC_V2!r}, {MAGIC_V3!r}, or {MAGIC_V4!r}, "
            f"got {raw_magic!r}. This tool only reads .llmac v2/v3/v4 files."
        )
    pos = MAGIC_LEN

    # JSON header
    header_len, pos = decode_varint(data, pos)
    header_dict = json.loads(data[pos:pos + header_len].decode("utf-8"))
    pos += header_len

    has_seek_table = bool(header_dict.get("has_seek_table", False)) if file_version >= 3 else False

    # LoRA binary section (v4+): varint(len) + bytes
    lora_bytes: bytes | None = None
    if file_version >= 4 and header_dict.get("has_lora", False):
        lora_len, pos = decode_varint(data, pos)
        lora_bytes = bytes(data[pos:pos + lora_len])
        pos += lora_len

    header = ACHeader(
        model_name        = header_dict["model_name"],
        tokenizer_name    = header_dict["tokenizer_name"],
        dtype             = header_dict.get("dtype", "bfloat16"),
        quantization      = header_dict.get("quantization", "none"),
        window_size       = header_dict["window_size"],
        num_tokens_total  = header_dict["num_tokens_total"],
        mask_ratio        = header_dict.get("mask_ratio", 1.0),
        ac_total          = header_dict.get("ac_total", DEFAULT_TOTAL),
        trust_remote_code = header_dict.get("trust_remote_code", False),
        batch_size        = header_dict.get("batch_size", 1),
        coder_type        = header_dict.get("coder_type", "range"),
        has_seek_table    = has_seek_table,
        lora_bytes        = lora_bytes,
        uses_kv_cache     = bool(header_dict.get("uses_kv_cache", False)),
    )

    # Number of windows
    num_windows, pos = decode_varint(data, pos)

    # Seek table (v3 with has_seek_table only)
    seek_deltas: list[int] = []
    if has_seek_table:
        for _ in range(num_windows):
            d, pos = decode_varint(data, pos)
            seek_deltas.append(d)

    payloads_start = pos
    actual_end = (num_windows - 1) if window_end is None else min(window_end, num_windows - 1)

    # Seek to window_start
    if window_start > 0:
        if seek_deltas:
            pos = payloads_start + sum(seek_deltas[:window_start])
        else:
            for _ in range(window_start):
                pos = _skip_ac_record(data, pos)

    # Parse windows window_start..actual_end
    windows: list[ACWindowData] = []
    for _ in range(window_start, actual_end + 1):
        win, pos = _parse_ac_record(data, pos)
        windows.append(win)

    # CRC32 check (always verifies the full file)
    crc_stored   = int.from_bytes(data[-4:], "little")
    crc_computed = zlib.crc32(bytes(data[:-4])) & 0xFFFFFFFF
    if crc_stored != crc_computed:
        raise ValueError(
            f"AC file CRC32 mismatch: stored={crc_stored:#010x}, "
            f"computed={crc_computed:#010x}. The file may be corrupted."
        )

    return header, windows
