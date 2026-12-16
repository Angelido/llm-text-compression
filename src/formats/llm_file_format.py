"""
llm_file_format.py — Binary Format and Serialization Utilities
==============================================================

FORMAT VERSION 12 — Changes from v11:
  - Overflow values in per-window payloads are now stored as varint(token_id)
    instead of varint(rank - max_rank - 1).  During decompression the stored
    token_id is used directly, bypassing the vocabulary sort for overflow
    positions.  Files with has_max_rank=0 are unaffected.
  - v9-v11 files (offset-encoded overflow) remain fully decompressible.

FORMAT VERSION 9 — Changes from v8:
  - Overflow values in per-window payloads are now stored as
    varint(rank - max_rank - 1) instead of varint(rank).
    This saves 1 byte for overflow ranks in [max_rank+1, max_rank+128),
    with no cost in the common case.  Decoders reconstruct the true rank
    as  offset + max_rank + 1.  Files with has_max_rank=0 are unaffected.
  - v4–v8 files are still fully decompressible.

FORMAT VERSION 8 — Changes from v7:
  - Header gains enc_param2 (u8) for the 'dense' encoder's k_bits setting.

FORMAT VERSION 6 — Changes from v5:
  - Header gains one new trailing field: rice_k (u8), always present.
    Only meaningful when rank_encoding_id == 2 (rice); stored as 0 for
    all other encodings.
  - v4 and v5 files are still decompressible; rice_k defaults to 0.

FORMAT VERSION 5 — Changes from v4:
  - Header gains rank_encoding_id (u8):
      0 = expgolomb  bit-packed exp-Golomb k=0 (default, same as v4)
      1 = varint     byte-aligned LEB128, one varint per rank
      2 = rice       Golomb-Rice with parameter k stored in rice_k (v6)
      3 = rle        zero-run-length + exp-Golomb for non-zero ranks
      4 = twostream  flag-bit stream (is_zero?) + exp-Golomb value stream
  - v4 files are still decompressible; rank_encoding_id defaults to 0.

FORMAT VERSION 4 — Changes from v3:
  - Visible token IDs are now varint-encoded (was 3-byte LE uint24).
  - Header gains has_max_rank / max_rank fields for the overflow escape mechanism.
  - Blob trailer: 4-byte CRC32 LE covering all preceding bytes.

Binary header layout (v6)
--------------------------
  MAGIC              : 4 bytes  ("LLM1")
  format_version     : u8
  model_name_len     : varint
  model_name         : UTF-8 bytes
  tokenizer_len      : varint
  tokenizer_name     : UTF-8 bytes
  dtype_id           : u8
  device_id          : u8
  quantization_id    : u8
  batch_size         : varint
  uses_bos           : u8  (0 or 1)
  num_windows        : varint
  [per-window]       : window_length (varint)
                       num_visible   (varint)
                       delta-encoded visible positions (varint list)
  has_max_rank       : u8  (0 or 1)
  [if has_max_rank=1]
    max_rank         : varint
  rank_encoding_id   : u8  (see encoding table above)  [v5+]
  rice_k             : u8  (Golomb-Rice parameter; 0 for non-rice)  [v6+]

Per-window payload layout (v6, length-prefixed by compress.py)
--------------------------------------------------------------
  visible_tokens  : num_visible × varint  (token IDs)
  rank_bytes_len  : varint
  rank_bytes      : encoding-specific rank stream (see rank_encoding_id):
    expgolomb   — exp-Golomb k=0 bit stream, MSB-first packed
    varint      — LEB128 byte stream, one varint per rank
    rice        — Golomb-Rice bit stream (unary quotient + k-bit remainder)
    rle         — exp-Golomb pairs (zero_run_len, nonzero_rank-1), bit-packed
    twostream   — varint(len_A) || stream_A (packed flag bits) || stream_B
                  (exp-Golomb(rank-1) for non-zero ranks, bit-packed)
  [if max_rank active in header]
    overflow_count  : varint
    overflow_values : overflow_count × varint  (true ranks for escaped positions)

Blob trailer (v4+, written/verified by compress.py / decompress.py)
--------------------------------------------------------------------
  crc32           : 4 bytes LE (CRC32 of everything before these 4 bytes)
"""

from dataclasses import dataclass, field
from coders.rank_coders import (
    _encode_ranks_expgolomb,
    _decode_ranks_expgolomb,
    _encode_ranks_rice,
    _decode_ranks_rice,
    _encode_ranks_egk,
    _decode_ranks_egk,
    _encode_ranks_zeta,
    _decode_ranks_zeta,
    _encode_ranks_dense,
    _decode_ranks_dense,
    _encode_ranks_delta,
    _decode_ranks_delta,
    _encode_ranks_rle,
    _decode_ranks_rle,
    _encode_ranks_twostream,
    _decode_ranks_twostream,
    _encode_ranks_varint,
    _decode_ranks_varint,
)


# ====================================================
# Format constants
# ====================================================

MAGIC = b"LLM1"
FORMAT_VERSION = 12
SUPPORTED_FORMAT_VERSIONS = {4, 5, 6, 7, 8, 9, 10, 11, 12}

DTYPE_REGISTRY: dict[str, int] = {
    "float32":  1,
    "float16":  2,
    "bfloat16": 3,
}
DTYPE_ID_REGISTRY: dict[int, str] = {v: k for k, v in DTYPE_REGISTRY.items()}

DEVICE_REGISTRY: dict[str, int] = {
    "cpu":  1,
    "cuda": 2,
    "mps":  3,
}
DEVICE_ID_REGISTRY: dict[int, str] = {v: k for k, v in DEVICE_REGISTRY.items()}

QUANTIZATION_REGISTRY: dict[str, int] = {
    "none": 0,
    "4bit": 1,
    "8bit": 2,
    "awq":  3,
    "gptq": 4,
}
QUANTIZATION_ID_REGISTRY: dict[int, str] = {v: k for k, v in QUANTIZATION_REGISTRY.items()}

RANK_ENCODING_REGISTRY: dict[str, int] = {
    "expgolomb": 0, "varint": 1, "rice": 2, "rle": 3, "twostream": 4,
    "egk": 5, "zeta": 6, "dense": 7, "delta": 8,
}
RANK_ENCODING_ID_REGISTRY: dict[int, str] = {v: k for k, v in RANK_ENCODING_REGISTRY.items()}


# ====================================================
# Dataclasses
# ====================================================

@dataclass
class WindowHeader:
    length: int
    visible_positions: list[int]


@dataclass
class CompressionHeader:
    format_version: int
    model_name: str
    tokenizer_name: str
    dtype_id: int
    device_id: int
    quantization_id: int
    batch_size: int
    uses_bos_prefix_for_full_mask: bool
    num_windows: int
    windows: list[WindowHeader]
    max_rank: int | None = field(default=None)
    rank_encoding_id: int = field(default=0)  # 0=expgolomb, 1=varint, 2=rice, 3=rle, 4=twostream, 5=egk, 6=zeta, 7=dense, 8=delta
    enc_param: int = field(default=0)         # encoding-specific param: k for rice/egk/zeta, s for dense
    has_seek_table: bool = field(default=False)
    enc_param2: int = field(default=0)   # k_bits for dense (1-8); 0 for all others / legacy
    lora_bytes: bytes | None = field(default=None)  # zstd-compressed zip of adapter (v10+)
    uses_kv_cache: bool = field(default=False)  # symmetric KV-cache pipeline (v11+)


# ====================================================
# Varint helpers
# ====================================================

def encode_varint(value: int) -> bytes:
    if value < 0:
        raise ValueError("Varint encoding supports only non-negative integers.")
    out = bytearray()
    while value >= 0x80:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value & 0x7F)
    return bytes(out)


def decode_varint(data: bytes | bytearray, offset: int = 0) -> tuple[int, int]:
    result = 0
    shift = 0
    pos = offset
    while pos < len(data):
        byte = data[pos]
        result |= (byte & 0x7F) << shift
        pos += 1
        if (byte & 0x80) == 0:
            return result, pos
        shift += 7
        if shift > 63:
            raise ValueError("Varint is too large.")
    raise ValueError("Incomplete varint: unexpected end of buffer.")


def encode_varint_list(values: list[int]) -> bytes:
    out = bytearray()
    for v in values:
        out.extend(encode_varint(v))
    return bytes(out)


def decode_varint_list(
    data: bytes | bytearray,
    count: int,
    offset: int = 0,
) -> tuple[list[int], int]:
    values: list[int] = []
    pos = offset
    for _ in range(count):
        v, pos = decode_varint(data, pos)
        values.append(v)
    return values, pos


# ====================================================
# Seek table helpers (v7)
# ====================================================

def encode_seek_table(deltas: list[int]) -> bytes:
    """Encode a seek table as N consecutive varints (one per window delta)."""
    out = bytearray()
    for d in deltas:
        out.extend(encode_varint(d))
    return bytes(out)


def decode_seek_table(
    data: bytes | bytearray,
    offset: int,
    num_windows: int,
) -> tuple[list[int], int]:
    """Decode num_windows varint deltas starting at offset. Returns (deltas, new_offset)."""
    deltas: list[int] = []
    pos = offset
    for _ in range(num_windows):
        d, pos = decode_varint(data, pos)
        deltas.append(d)
    return deltas, pos


# ====================================================
# Delta position helpers
# ====================================================

def encode_delta_positions(positions: list[int]) -> list[int]:
    if not positions:
        return []
    deltas = [positions[0]]
    for prev, curr in zip(positions, positions[1:]):
        if curr < prev:
            raise ValueError("Positions must be sorted in non-decreasing order.")
        deltas.append(curr - prev)
    return deltas


def decode_delta_positions(deltas: list[int]) -> list[int]:
    positions: list[int] = []
    current = 0
    for idx, delta in enumerate(deltas):
        if delta < 0:
            raise ValueError("Delta positions must be non-negative.")
        current = delta if idx == 0 else current + delta
        positions.append(current)
    return positions

# ====================================================
# Window payload encoding / decoding (v4 / v5)
# ====================================================

def encode_window_payload(
    visible_token_ids: list[int],
    ranks: list[int],
    max_rank: int | None = None,
    rank_encoding: str = "expgolomb",
    enc_param: int = 0,
    enc_param2: int = 0,
    compressed_token_ids: list[int] | None = None,
) -> bytes:
    """
    Encode a single window's payload.

    Layout
    ------
    - visible token IDs : num_visible × varint
    - rank_bytes_len    : varint
    - rank section      : encoding-specific byte stream (see rank_encoding)
    - [if max_rank active]
        overflow_count  : varint
        overflow_values : overflow_count × varint(token_id)  [v12+]
    """
    out = bytearray()

    for token_id in visible_token_ids:
        out.extend(encode_varint(token_id))

    if rank_encoding == "varint":
        rank_bytes, overflow = _encode_ranks_varint(ranks, max_rank)
    elif rank_encoding == "rice":
        rank_bytes, overflow = _encode_ranks_rice(ranks, enc_param, max_rank)
    elif rank_encoding == "rle":
        rank_bytes, overflow = _encode_ranks_rle(ranks, max_rank)
    elif rank_encoding == "twostream":
        rank_bytes, overflow = _encode_ranks_twostream(ranks, max_rank)
    elif rank_encoding == "egk":
        rank_bytes, overflow = _encode_ranks_egk(ranks, enc_param, max_rank)
    elif rank_encoding == "zeta":
        rank_bytes, overflow = _encode_ranks_zeta(ranks, enc_param, max_rank)
    elif rank_encoding == "dense":
        k_bits = enc_param2 if enc_param2 != 0 else 8
        rank_bytes, overflow = _encode_ranks_dense(ranks, enc_param, k_bits, max_rank)
    elif rank_encoding == "delta":
        rank_bytes, overflow = _encode_ranks_delta(ranks, max_rank)
    else:  # expgolomb (default)
        rank_bytes, overflow = _encode_ranks_expgolomb(ranks, max_rank)

    out.extend(encode_varint(len(rank_bytes)))
    out.extend(rank_bytes)

    if max_rank is not None:
        # overflow list contains the true ranks at overflow positions, in order.
        # Find their indices in the compressed-ranks list to look up token_ids.
        overflow_indices = [i for i, r in enumerate(ranks) if r > max_rank]
        out.extend(encode_varint(len(overflow_indices)))
        for i in overflow_indices:
            if compressed_token_ids is not None:
                out.extend(encode_varint(compressed_token_ids[i]))
            else:
                # Fallback (legacy callers without token_ids): store rank-offset.
                out.extend(encode_varint(ranks[i] - max_rank - 1))

    return bytes(out)


def decode_window_payload(
    data: bytes | bytearray,
    visible_positions: list[int],
    window_length: int,
    outer_offset: int = 0,
    max_rank: int | None = None,
    rank_encoding: str = "expgolomb",
    enc_param: int = 0,
    enc_param2: int = 0,
    overflow_offset: bool = False,
    overflow_is_token_ids: bool = False,
) -> tuple[list[int], int, dict[int, int]]:
    """
    Decode a window payload and reassemble the encoded_window list.

    The encoded_window list has `window_length` entries:
      - visible positions    → original token IDs
      - compressed positions → rank values (after overflow substitution)

    Parameters
    ----------
    data : bytes | bytearray
        Payload bytes (already length-de-prefixed).
    visible_positions : list[int]
        Visible positions from the window header (sorted).
    window_length : int
        Total tokens in the scheduled window.
    outer_offset : int
        Byte offset inside `data` where this payload starts.
    max_rank : int | None
        When set, the escape value in the rank stream is max_rank + 1.
    rank_encoding : str
        'expgolomb' or 'varint' — must match what was used during compression.

    Returns
    -------
    tuple[list[int], int, dict[int, int]]
        (encoded_window, new_outer_offset, overflow_by_window_pos)
        overflow_by_window_pos maps window position → token_id for v12+ overflow
        positions; empty for v9-v11 (offset-encoded) and no-overflow cases.
    """
    pos = outer_offset
    visible_set = set(visible_positions)
    num_visible = len(visible_positions)
    num_compressed = window_length - num_visible

    visible_token_ids: list[int] = []
    for _ in range(num_visible):
        token_id, pos = decode_varint(data, pos)
        visible_token_ids.append(token_id)

    rank_section_len, pos = decode_varint(data, pos)
    rank_bytes = data[pos:pos + rank_section_len]
    pos += rank_section_len

    overflow: list[int] = []
    overflow_token_ids_v12: list[int] = []
    if max_rank is not None:
        overflow_count, pos = decode_varint(data, pos)
        for _ in range(overflow_count):
            v, pos = decode_varint(data, pos)
            if overflow_is_token_ids:
                # v12+: overflow values are token_ids; use sentinel ranks for decoder.
                overflow_token_ids_v12.append(v)
                overflow.append(max_rank + 1)
            else:
                overflow.append(v + max_rank + 1 if overflow_offset else v)

    if rank_encoding == "varint":
        ranks = _decode_ranks_varint(rank_bytes, num_compressed, max_rank, overflow)
    elif rank_encoding == "rice":
        ranks = _decode_ranks_rice(rank_bytes, num_compressed, enc_param, max_rank, overflow)
    elif rank_encoding == "rle":
        ranks = _decode_ranks_rle(rank_bytes, num_compressed, max_rank, overflow)
    elif rank_encoding == "twostream":
        ranks = _decode_ranks_twostream(rank_bytes, num_compressed, max_rank, overflow)
    elif rank_encoding == "egk":
        ranks = _decode_ranks_egk(rank_bytes, num_compressed, enc_param, max_rank, overflow)
    elif rank_encoding == "zeta":
        ranks = _decode_ranks_zeta(rank_bytes, num_compressed, enc_param, max_rank, overflow)
    elif rank_encoding == "dense":
        k_bits = enc_param2 if enc_param2 != 0 else 8
        ranks = _decode_ranks_dense(rank_bytes, num_compressed, enc_param, k_bits)
    elif rank_encoding == "delta":
        ranks = _decode_ranks_delta(rank_bytes, num_compressed, max_rank, overflow)
    else:  # expgolomb
        ranks = _decode_ranks_expgolomb(rank_bytes, num_compressed, max_rank, overflow)

    # Reassemble into the full encoded_window list
    encoded_window = [0] * window_length
    sorted_visible = sorted(visible_positions)
    for idx, vpos in enumerate(sorted_visible):
        encoded_window[vpos] = visible_token_ids[idx]

    compressed_positions = sorted(p for p in range(window_length) if p not in visible_set)
    for idx, cpos in enumerate(compressed_positions):
        encoded_window[cpos] = ranks[idx]

    # Build overflow_by_window_pos for v12+: map window_position → token_id.
    # Overflow positions are those where the sentinel (max_rank+1) was placed.
    overflow_by_window_pos: dict[int, int] = {}
    if overflow_is_token_ids and overflow_token_ids_v12:
        overflow_compressed_indices = [
            ci for ci, r in enumerate(ranks) if r > max_rank
        ]
        for k, ci in enumerate(overflow_compressed_indices):
            overflow_by_window_pos[compressed_positions[ci]] = overflow_token_ids_v12[k]

    return encoded_window, pos, overflow_by_window_pos


def encode_window_payloads(
    encoded_windows: list[list[int]],
    visible_positions_per_window: list[list[int]],
    max_rank: int | None = None,
    rank_encoding: str = "expgolomb",
    enc_param: int = 0,
    enc_param2: int = 0,
    compressed_token_ids_per_window: list[list[int]] | None = None,
) -> list[bytes]:
    """
    Encode all window payloads for writing into the compressed blob.

    Each payload is returned without an outer length prefix; the caller
    (compress.py) prepends ``encode_varint(len(payload))`` before the bytes.

    Parameters
    ----------
    encoded_windows : list[list[int]]
        Full window lists where visible positions hold original token IDs
        and compressed positions hold rank values.
    visible_positions_per_window : list[list[int]]
        Visible positions for each window (from the masking phase).
    max_rank : int | None
        When set, ranks above this threshold are stored via escape mechanism.
    rank_encoding : str
        'expgolomb' (default) or 'varint'.
    compressed_token_ids_per_window : list[list[int]] | None
        Original token IDs at compressed positions (v12+ overflow encoding).
        When provided, overflow values are stored as token_ids; otherwise the
        legacy rank-offset fallback is used.
    """
    if len(encoded_windows) != len(visible_positions_per_window):
        raise ValueError(
            "encoded_windows and visible_positions_per_window must have the same length."
        )

    payloads: list[bytes] = []

    for w, (window, vis_positions) in enumerate(
        zip(encoded_windows, visible_positions_per_window)
    ):
        visible_set = set(vis_positions)
        visible_ids = [window[p] for p in sorted(vis_positions)]
        compressed_ranks = [window[p] for p in range(len(window)) if p not in visible_set]
        ctids = (
            compressed_token_ids_per_window[w]
            if compressed_token_ids_per_window is not None
            else None
        )
        payloads.append(
            encode_window_payload(
                visible_ids, compressed_ranks,
                max_rank=max_rank,
                rank_encoding=rank_encoding,
                enc_param=enc_param,
                enc_param2=enc_param2,
                compressed_token_ids=ctids,
            )
        )

    return payloads


# ====================================================
# Registry helpers
# ====================================================

def _get_id(registry: dict[str, int], key: str, label: str) -> int:
    if key not in registry:
        raise ValueError(f"Unsupported {label}: '{key}'.")
    return registry[key]


def _get_name(registry: dict[int, str], key: int, label: str) -> str:
    if key not in registry:
        raise ValueError(f"Unsupported {label} ID: {key}.")
    return registry[key]


# ====================================================
# Header builders
# ====================================================

def build_window_header(
    window_length: int,
    visible_positions: list[int],
) -> WindowHeader:
    if window_length <= 0:
        raise ValueError("window_length must be greater than 0.")
    visible_positions = sorted(set(visible_positions))
    for pos in visible_positions:
        if pos < 0 or pos >= window_length:
            raise ValueError(
                f"Invalid visible position {pos}. Valid range is [0, {window_length - 1}]."
            )
    return WindowHeader(length=window_length, visible_positions=visible_positions)


def build_compression_header(
    model_name: str,
    tokenizer_name: str,
    dtype_name: str,
    device: str,
    quantization: str,
    batch_size: int,
    windows,
    visible_positions_per_window: list[list[int]],
    uses_bos_prefix_for_full_mask: bool,
    max_rank: int | None = None,
    rank_encoding: str = "expgolomb",
    enc_param: int = 0,
    enc_param2: int = 0,
    has_seek_table: bool = False,
    lora_bytes: bytes | None = None,
    uses_kv_cache: bool = False,
) -> CompressionHeader:
    """
    Build the global compression header from runtime metadata.

    Parameters
    ----------
    model_name : str
        Arbitrary HuggingFace model name or local path.
    tokenizer_name : str
        Arbitrary HuggingFace tokenizer name or local path.
    dtype_name : str
        One of 'float32', 'float16', 'bfloat16'.
    device : str
        One of 'cpu', 'cuda', 'mps'.
    quantization : str
        One of 'none', '4bit', '8bit', 'awq', 'gptq'.
    batch_size : int
        Inference batch size.
    windows : list[torch.Tensor]
        Token windows, each with shape [1, seq_len].
    visible_positions_per_window : list[list[int]]
        Visible positions for each window.
    uses_bos_prefix_for_full_mask : bool
        Whether an artificial BOS prefix was prepended.
    max_rank : int | None
        When set, ranks above this threshold use the escape mechanism.
    rank_encoding : str
        'expgolomb' (default) or 'varint'.
    """
    import torch

    if len(windows) != len(visible_positions_per_window):
        raise ValueError(
            "windows and visible_positions_per_window must have the same length."
        )
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than 0.")

    window_headers: list[WindowHeader] = []
    for idx, (window, vis_pos) in enumerate(zip(windows, visible_positions_per_window)):
        if not isinstance(window, torch.Tensor) or window.ndim != 2 or window.shape[0] != 1:
            raise ValueError(f"windows[{idx}] must have shape [1, seq_len].")
        window_headers.append(
            build_window_header(
                window_length=int(window.shape[1]),
                visible_positions=vis_pos,
            )
        )

    return CompressionHeader(
        format_version=FORMAT_VERSION,
        model_name=model_name,
        tokenizer_name=tokenizer_name,
        dtype_id=_get_id(DTYPE_REGISTRY, dtype_name, "dtype"),
        device_id=_get_id(DEVICE_REGISTRY, device, "device"),
        quantization_id=_get_id(QUANTIZATION_REGISTRY, quantization, "quantization"),
        batch_size=batch_size,
        uses_bos_prefix_for_full_mask=uses_bos_prefix_for_full_mask,
        num_windows=len(window_headers),
        windows=window_headers,
        max_rank=max_rank,
        rank_encoding_id=_get_id(RANK_ENCODING_REGISTRY, rank_encoding, "rank_encoding"),
        enc_param=enc_param,
        enc_param2=enc_param2,
        has_seek_table=has_seek_table,
        lora_bytes=lora_bytes,
        uses_kv_cache=uses_kv_cache,
    )


# ====================================================
# Header serialization
# ====================================================

def _encode_u8(value: int) -> bytes:
    if not (0 <= value <= 255):
        raise ValueError("Expected an unsigned 8-bit integer in the range [0, 255].")
    return bytes([value])


def _encode_string(s: str) -> bytes:
    encoded = s.encode("utf-8")
    return encode_varint(len(encoded)) + encoded


def serialize_window_header(wh: WindowHeader) -> bytes:
    visible_deltas = encode_delta_positions(sorted(wh.visible_positions))
    out = bytearray()
    out.extend(encode_varint(wh.length))
    out.extend(encode_varint(len(wh.visible_positions)))
    out.extend(encode_varint_list(visible_deltas))
    return bytes(out)


def serialize_compression_header(header: CompressionHeader) -> bytes:
    """
    Serialize the global compression header into bytes (format v5).
    """
    if header.num_windows != len(header.windows):
        raise ValueError("header.num_windows does not match len(header.windows).")

    out = bytearray()
    out.extend(MAGIC)
    out.extend(_encode_u8(header.format_version))
    out.extend(_encode_string(header.model_name))
    out.extend(_encode_string(header.tokenizer_name))
    out.extend(_encode_u8(header.dtype_id))
    out.extend(_encode_u8(header.device_id))
    out.extend(_encode_u8(header.quantization_id))
    out.extend(encode_varint(header.batch_size))
    out.extend(_encode_u8(1 if header.uses_bos_prefix_for_full_mask else 0))
    out.extend(encode_varint(header.num_windows))
    for wh in header.windows:
        out.extend(serialize_window_header(wh))
    # max_rank fields (v4+)
    if header.max_rank is not None:
        out.extend(_encode_u8(1))
        out.extend(encode_varint(header.max_rank))
    else:
        out.extend(_encode_u8(0))
    # rank_encoding_id (v5+)
    out.extend(_encode_u8(header.rank_encoding_id))
    # enc_param (v6): always written; non-parameterized encodings store 0
    out.extend(_encode_u8(header.enc_param))
    # has_seek_table (v7): always written
    out.extend(_encode_u8(1 if header.has_seek_table else 0))
    # enc_param2 (v8): k_bits for dense (0 = legacy k_bits=8)
    out.extend(_encode_u8(header.enc_param2))
    # lora (v10): has_lora u8, then varint(len) + bytes if present
    if header.lora_bytes is not None:
        out.extend(_encode_u8(1))
        out.extend(encode_varint(len(header.lora_bytes)))
        out.extend(header.lora_bytes)
    else:
        out.extend(_encode_u8(0))
    # uses_kv_cache (v11)
    out.extend(_encode_u8(1 if header.uses_kv_cache else 0))
    return bytes(out)


# ====================================================
# Header deserialization
# ====================================================

def _decode_string(data: bytes | bytearray, offset: int) -> tuple[str, int]:
    length, offset = decode_varint(data, offset)
    s = data[offset:offset + length].decode("utf-8")
    return s, offset + length


def deserialize_window_header(
    data: bytes | bytearray,
    offset: int = 0,
) -> tuple[WindowHeader, int]:
    window_length, offset = decode_varint(data, offset)
    num_visible, offset = decode_varint(data, offset)
    visible_deltas, offset = decode_varint_list(data, num_visible, offset)
    visible_positions = decode_delta_positions(visible_deltas)
    return build_window_header(window_length, visible_positions), offset


def deserialize_compression_header(
    data: bytes | bytearray,
    offset: int = 0,
) -> tuple[CompressionHeader, int]:
    """
    Deserialize the global compression header from a byte buffer (v4 format).

    Raises
    ------
    ValueError
        If the header is incomplete, malformed, or uses an unsupported version.
    """
    if len(data) - offset < len(MAGIC) + 1:
        raise ValueError("Input buffer is too small to contain a valid header.")

    magic = data[offset:offset + len(MAGIC)]
    offset += len(MAGIC)
    if magic != MAGIC:
        raise ValueError(f"Invalid file magic: expected {MAGIC!r}, found {magic!r}.")

    format_version = data[offset]
    offset += 1
    if format_version not in SUPPORTED_FORMAT_VERSIONS:
        raise ValueError(
            f"Unsupported format version {format_version}. "
            f"Supported versions: {sorted(SUPPORTED_FORMAT_VERSIONS)}."
        )

    model_name, offset = _decode_string(data, offset)
    tokenizer_name, offset = _decode_string(data, offset)

    dtype_id = data[offset]; offset += 1
    device_id = data[offset]; offset += 1
    quantization_id = data[offset]; offset += 1

    batch_size, offset = decode_varint(data, offset)
    if batch_size <= 0:
        raise ValueError(f"Invalid batch_size in header: {batch_size}.")

    uses_bos_raw = data[offset]; offset += 1
    if uses_bos_raw not in (0, 1):
        raise ValueError(f"Invalid uses_bos flag: {uses_bos_raw}.")
    uses_bos = bool(uses_bos_raw)

    num_windows, offset = decode_varint(data, offset)
    if num_windows < 0:
        raise ValueError(f"Invalid number of windows in header: {num_windows}.")

    windows: list[WindowHeader] = []
    for _ in range(num_windows):
        wh, offset = deserialize_window_header(data, offset)
        windows.append(wh)

    # max_rank fields (v4+)
    has_max_rank = data[offset]; offset += 1
    if has_max_rank not in (0, 1):
        raise ValueError(f"Invalid has_max_rank flag: {has_max_rank}.")
    max_rank: int | None = None
    if has_max_rank == 1:
        max_rank, offset = decode_varint(data, offset)

    # rank_encoding_id (v5+); v4 files implicitly use expgolomb (id=0)
    if format_version >= 5:
        rank_encoding_id = data[offset]; offset += 1
        if rank_encoding_id not in RANK_ENCODING_ID_REGISTRY:
            raise ValueError(f"Unknown rank_encoding_id: {rank_encoding_id}.")
    else:
        rank_encoding_id = 0

    # enc_param (v6+); earlier versions default to 0
    if format_version >= 6:
        enc_param = data[offset]; offset += 1
    else:
        enc_param = 0

    # has_seek_table (v7+); earlier versions default to False
    if format_version >= 7:
        has_seek_table_raw = data[offset]; offset += 1
        if has_seek_table_raw not in (0, 1):
            raise ValueError(f"Invalid has_seek_table flag: {has_seek_table_raw}.")
        has_seek_table = bool(has_seek_table_raw)
    else:
        has_seek_table = False

    # enc_param2 (v8+); earlier versions default to 0 (k_bits=8 for dense)
    if format_version >= 8:
        enc_param2 = data[offset]; offset += 1
    else:
        enc_param2 = 0

    # lora (v10+); earlier versions have no LoRA section
    lora_bytes: bytes | None = None
    if format_version >= 10:
        has_lora = data[offset]; offset += 1
        if has_lora not in (0, 1):
            raise ValueError(f"Invalid has_lora flag: {has_lora}.")
        if has_lora:
            lora_len, offset = decode_varint(data, offset)
            lora_bytes = bytes(data[offset:offset + lora_len])
            offset += lora_len

    # uses_kv_cache (v11+); earlier versions default to False
    if format_version >= 11:
        uses_kv_cache = bool(data[offset]); offset += 1
    else:
        uses_kv_cache = False

    # Validate registry IDs (raises ValueError for unknown IDs)
    _get_name(DTYPE_ID_REGISTRY, dtype_id, "dtype")
    _get_name(DEVICE_ID_REGISTRY, device_id, "device")
    _get_name(QUANTIZATION_ID_REGISTRY, quantization_id, "quantization")

    return CompressionHeader(
        format_version=format_version,
        model_name=model_name,
        tokenizer_name=tokenizer_name,
        dtype_id=dtype_id,
        device_id=device_id,
        quantization_id=quantization_id,
        batch_size=batch_size,
        uses_bos_prefix_for_full_mask=uses_bos,
        num_windows=num_windows,
        windows=windows,
        max_rank=max_rank,
        rank_encoding_id=rank_encoding_id,
        enc_param=enc_param,
        enc_param2=enc_param2,
        has_seek_table=has_seek_table,
        lora_bytes=lora_bytes,
        uses_kv_cache=uses_kv_cache,
    ), offset


# ====================================================
# Payload deserialization
# ====================================================

def deserialize_window_payloads(
    data: bytes | bytearray,
    header: CompressionHeader,
    offset: int = 0,
    windows_override: list[WindowHeader] | None = None,
) -> tuple[list[list[int]], int]:
    """
    Deserialize all window payloads using the window metadata from the header.

    Parameters
    ----------
    data : bytes | bytearray
        The raw payload data buffer.
    header : CompressionHeader
        The compression header (used for encoding parameters and, when
        windows_override is None, for the window list).
    offset : int
        Byte offset into data where reading starts.
    windows_override : list[WindowHeader] | None
        When set, iterate over this list instead of header.windows. Reads
        sequentially from offset; the caller must pre-seek to the correct
        position if skipping windows is desired.

    Returns
    -------
    tuple[list[list[int]], int, list[dict[int, int]]]
        - encoded_windows: one list per window, reassembled with visible token
          IDs and rank values at their respective positions.
        - new offset after the last payload.
        - overflow_maps: one dict per window mapping window_position → token_id
          for v12+ overflow positions; empty dicts for v9-v11.
    """
    payloads: list[list[int]] = []
    overflow_maps: list[dict[int, int]] = []
    pos = offset
    rank_encoding = RANK_ENCODING_ID_REGISTRY.get(header.rank_encoding_id, "expgolomb")
    _overflow_is_token_ids = header.format_version >= 12
    windows_to_use = windows_override if windows_override is not None else header.windows
    for wh in windows_to_use:
        payload_len, pos = decode_varint(data, pos)
        payload_data = data[pos:pos + payload_len]
        pos += payload_len
        encoded_window, _, overflow_by_pos = decode_window_payload(
            data=payload_data,
            visible_positions=wh.visible_positions,
            window_length=wh.length,
            outer_offset=0,
            max_rank=header.max_rank,
            rank_encoding=rank_encoding,
            enc_param=header.enc_param,
            enc_param2=header.enc_param2,
            overflow_offset=header.format_version >= 9,
            overflow_is_token_ids=_overflow_is_token_ids,
        )
        payloads.append(encoded_window)
        overflow_maps.append(overflow_by_pos)
    return payloads, pos, overflow_maps


# ====================================================
# Metadata reconstruction
# ====================================================

def recover_compression_metadata(header: CompressionHeader) -> dict[str, object]:
    """
    Convert a decoded header into a human-readable metadata dictionary.

    Keys
    ----
    format_version, model_name, tokenizer_name, dtype_name, device_name,
    quantization, batch_size, uses_bos_prefix_for_full_mask, num_windows,
    window_lengths, visible_positions_per_window, max_rank, rank_encoding
    """
    return {
        "format_version": header.format_version,
        "model_name": header.model_name,
        "tokenizer_name": header.tokenizer_name,
        "dtype_name": _get_name(DTYPE_ID_REGISTRY, header.dtype_id, "dtype"),
        "device_name": _get_name(DEVICE_ID_REGISTRY, header.device_id, "device"),
        "quantization": _get_name(QUANTIZATION_ID_REGISTRY, header.quantization_id, "quantization"),
        "batch_size": header.batch_size,
        "uses_bos_prefix_for_full_mask": header.uses_bos_prefix_for_full_mask,
        "num_windows": header.num_windows,
        "window_lengths": [wh.length for wh in header.windows],
        "visible_positions_per_window": [wh.visible_positions for wh in header.windows],
        "max_rank": header.max_rank,
        "rank_encoding": _get_name(RANK_ENCODING_ID_REGISTRY, header.rank_encoding_id, "rank_encoding"),
        "enc_param": header.enc_param,
        "enc_param2": header.enc_param2,
    }
