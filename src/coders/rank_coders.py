"""
rank_coders.py — Rank encoding/decoding and optimal-parameter search.

Moved from llm_file_format.py. Contains:
  - Bit-stream I/O (_BitWriter, _BitReader)
  - Nine rank encoder/decoder pairs (_encode_ranks_* / _decode_ranks_*)
  - Bit-cost helpers (eg_bits, _vb, _rank_direct_bits, _escape_bits)
  - Optimal-parameter finders (find_optimal_*)
"""


# ====================================================
# Private varint helpers (used internally by twostream/varint rank coders)
# ====================================================

def _encode_varint(value: int) -> bytes:
    if value < 0:
        raise ValueError("Varint encoding supports only non-negative integers.")
    out = bytearray()
    while value >= 0x80:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value & 0x7F)
    return bytes(out)


def _decode_varint(data: bytes | bytearray, offset: int = 0) -> tuple[int, int]:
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


# ====================================================
# Bit-level I/O for exp-Golomb coding
# ====================================================

class _BitWriter:
    """Write individual bits into a growing byte buffer (MSB first)."""

    def __init__(self) -> None:
        self._buf = bytearray()
        self._current = 0
        self._count = 0

    def write_bit(self, bit: int) -> None:
        self._current = (self._current << 1) | (bit & 1)
        self._count += 1
        if self._count == 8:
            self._buf.append(self._current)
            self._current = 0
            self._count = 0

    def write_bits(self, value: int, num_bits: int) -> None:
        for shift in range(num_bits - 1, -1, -1):
            self.write_bit((value >> shift) & 1)

    def flush(self) -> bytes:
        """Return all written bytes, padding the last byte with zeros."""
        if self._count > 0:
            self._buf.append(self._current << (8 - self._count))
        return bytes(self._buf)


class _BitReader:
    """Read individual bits from a byte buffer (MSB first)."""

    def __init__(self, data: bytes | bytearray) -> None:
        self._data = data
        self._byte_pos = 0
        self._bit_pos = 0  # 0..7, MSB first within each byte

    def read_bit(self) -> int:
        if self._byte_pos >= len(self._data):
            raise ValueError("Unexpected end of bit stream.")
        bit = (self._data[self._byte_pos] >> (7 - self._bit_pos)) & 1
        self._bit_pos += 1
        if self._bit_pos == 8:
            self._bit_pos = 0
            self._byte_pos += 1
        return bit


def _write_exp_golomb_k0(writer: _BitWriter, value: int) -> None:
    """
    Encode a non-negative integer using exp-Golomb k=0 coding.

    Bit lengths for common ranks:
      0  →  1 bit
      1  →  3 bits
      2  →  3 bits
      3-6 → 5 bits
      7-14 → 7 bits
    """
    if value < 0:
        raise ValueError("exp-Golomb supports only non-negative integers.")
    n = value + 1          # n >= 1
    bits = n.bit_length()  # floor(log2(n)) + 1
    writer.write_bits(0, bits - 1)   # leading zeros
    writer.write_bits(n, bits)       # binary representation of n


def _read_exp_golomb_k0(reader: _BitReader) -> int:
    """Decode one exp-Golomb k=0 value from the reader."""
    leading_zeros = 0
    while reader.read_bit() == 0:
        leading_zeros += 1
    remaining = 0
    for _ in range(leading_zeros):
        remaining = (remaining << 1) | reader.read_bit()
    n = (1 << leading_zeros) | remaining
    return n - 1


# ====================================================
# Exp-Golomb rank encoding / decoding (v4+)
# ====================================================

def _encode_ranks_expgolomb(
    ranks: list[int],
    max_rank: int | None,
) -> tuple[bytes, list[int]]:
    writer = _BitWriter()
    overflow: list[int] = []
    if max_rank is None:
        for rank in ranks:
            _write_exp_golomb_k0(writer, rank)
    else:
        escape = max_rank + 1
        for rank in ranks:
            if rank <= max_rank:
                _write_exp_golomb_k0(writer, rank)
            else:
                _write_exp_golomb_k0(writer, escape)
                overflow.append(rank)
    return writer.flush(), overflow


def _decode_ranks_expgolomb(
    rank_data: bytes | bytearray,
    count: int,
    max_rank: int | None,
    overflow_values: list[int],
) -> list[int]:
    reader = _BitReader(rank_data)
    ranks: list[int] = []
    overflow_cursor = 0
    escape = (max_rank + 1) if max_rank is not None else None
    for _ in range(count):
        raw = _read_exp_golomb_k0(reader)
        if escape is not None and raw == escape:
            ranks.append(overflow_values[overflow_cursor])
            overflow_cursor += 1
        else:
            ranks.append(raw)
    return ranks


# ====================================================
# Rice(k) rank encoding / decoding
# ====================================================

def _encode_ranks_rice(
    ranks: list[int],
    k: int,
    max_rank: int | None,
) -> tuple[bytes, list[int]]:
    """
    Golomb-Rice coding with parameter k (M = 2^k).

    Each rank n is split into:
      q = n >> k          (quotient)  → encoded as unary: q zeros then a 1
      r = n & (2^k - 1)  (remainder) → k bits, MSB first

    For k=0: pure unary coding — 1 bit for rank 0, 2 for rank 1, etc.
    Best combined with --max-rank to bound the unary prefix length.
    """
    writer = _BitWriter()
    overflow: list[int] = []
    mask = (1 << k) - 1
    escape = (max_rank + 1) if max_rank is not None else None

    for rank in ranks:
        if escape is not None and rank > max_rank:
            overflow.append(rank)
            rank = escape  # encode the escape value normally
        q = rank >> k
        r = rank & mask
        for _ in range(q):
            writer.write_bit(0)
        writer.write_bit(1)
        if k > 0:
            writer.write_bits(r, k)

    return writer.flush(), overflow


def _decode_ranks_rice(
    rank_data: bytes | bytearray,
    count: int,
    k: int,
    max_rank: int | None,
    overflow_values: list[int],
) -> list[int]:
    reader = _BitReader(rank_data)
    ranks: list[int] = []
    overflow_cursor = 0
    escape = (max_rank + 1) if max_rank is not None else None

    for _ in range(count):
        q = 0
        while reader.read_bit() == 0:
            q += 1
        r = 0
        for _ in range(k):
            r = (r << 1) | reader.read_bit()
        rank = (q << k) | r
        if escape is not None and rank == escape:
            ranks.append(overflow_values[overflow_cursor])
            overflow_cursor += 1
        else:
            ranks.append(rank)

    return ranks


# ====================================================
# EGK rank encoding / decoding  (Exp-Golomb k>0)
# encode r: gamma(r>>k + 1)  +  (r & (2^k-1)) in k bits.  k=0 ≡ expgolomb.
# ====================================================

def _encode_ranks_egk(
    ranks: list[int],
    k: int,
    max_rank: int | None,
) -> tuple[bytes, list[int]]:
    writer = _BitWriter()
    overflow: list[int] = []
    mask = (1 << k) - 1
    escape = (max_rank + 1) if max_rank is not None else None
    for rank in ranks:
        if escape is not None and rank > max_rank:
            overflow.append(rank)
            rank = escape
        _write_exp_golomb_k0(writer, rank >> k)
        if k > 0:
            writer.write_bits(rank & mask, k)
    return writer.flush(), overflow


def _decode_ranks_egk(
    rank_data: bytes | bytearray,
    count: int,
    k: int,
    max_rank: int | None,
    overflow_values: list[int],
) -> list[int]:
    reader = _BitReader(rank_data)
    ranks: list[int] = []
    overflow_cursor = 0
    escape = (max_rank + 1) if max_rank is not None else None
    for _ in range(count):
        q = _read_exp_golomb_k0(reader)
        rem = 0
        for _ in range(k):
            rem = (rem << 1) | reader.read_bit()
        rank = (q << k) | rem
        if escape is not None and rank == escape:
            ranks.append(overflow_values[overflow_cursor])
            overflow_cursor += 1
        else:
            ranks.append(rank)
    return ranks


# ====================================================
# Zeta code ζ_k  (Boldi & Vigna, "Codes for the World Wide Web", 2004, Def 3.2)
# For x=rank+1, h=floor(log2(x)/k):
#   write unary(h+1) = h zeros + 1 one
#   write minimal binary code of offset=(x-2^(kh)) in [0, 2^(k(h+1))-2^(kh)-1]
#   simplification: threshold=2^(kh), s=k(h+1)
#     offset < threshold → s-1 bits; else → offset+threshold in s bits
# ζ_1 = Elias γ
# ====================================================

def _write_zeta_k(writer: _BitWriter, value: int, k: int) -> None:
    if k < 1:
        raise ValueError(f"zeta k must be >= 1, got {k}.")
    x = value + 1
    h = (x.bit_length() - 1) // k
    for _ in range(h):
        writer.write_bit(0)
    writer.write_bit(1)
    offset = x - (1 << (k * h))
    threshold = 1 << (k * h)
    s = k * (h + 1)
    if offset < threshold:
        writer.write_bits(offset, s - 1)
    else:
        writer.write_bits(offset + threshold, s)


def _read_zeta_k(reader: _BitReader, k: int) -> int:
    h = 0
    while reader.read_bit() == 0:
        h += 1
    s = k * (h + 1)
    threshold = 1 << (k * h)
    v = 0
    for _ in range(s - 1):
        v = (v << 1) | reader.read_bit()
    if v < threshold:
        offset = v
    else:
        lsb = reader.read_bit()
        offset = (v << 1 | lsb) - threshold
    return offset + (1 << (k * h)) - 1


def _encode_ranks_zeta(
    ranks: list[int],
    k: int,
    max_rank: int | None,
) -> tuple[bytes, list[int]]:
    writer = _BitWriter()
    overflow: list[int] = []
    escape = (max_rank + 1) if max_rank is not None else None
    for rank in ranks:
        if escape is not None and rank > max_rank:
            overflow.append(rank)
            rank = escape
        _write_zeta_k(writer, rank, k)
    return writer.flush(), overflow


def _decode_ranks_zeta(
    rank_data: bytes | bytearray,
    count: int,
    k: int,
    max_rank: int | None,
    overflow_values: list[int],
) -> list[int]:
    reader = _BitReader(rank_data)
    ranks: list[int] = []
    overflow_cursor = 0
    escape = (max_rank + 1) if max_rank is not None else None
    for _ in range(count):
        rank = _read_zeta_k(reader, k)
        if escape is not None and rank == escape:
            ranks.append(overflow_values[overflow_cursor])
            overflow_cursor += 1
        else:
            ranks.append(rank)
    return ranks


# ====================================================
# Dense (s,c) byte code — byte-aligned, no bit packing
# s in [1,254], c=256-s; stop bytes in [0,s-1], continuers in [s,255]
# Reference: Blandford & Blelloch (2002), Fenwick & Zobel
# ====================================================

def _sc_symbol_len(r: int, s: int, k_bits: int = 8) -> int:
    """Symbol count of the (s, 2^k_bits − s)-dense codeword for r."""
    c = (1 << k_bits) - s
    if r < s:
        return 1
    n, length = r // s, 1
    while n > 0:
        n = (n - 1) // c
        length += 1
    return length


def _sc_symbols(r: int, s: int, k_bits: int = 8) -> list[int]:
    """Symbol sequence for the (s, 2^k_bits − s)-dense codeword for r (big-endian)."""
    c = (1 << k_bits) - s
    digits = [r % s]
    n = r // s
    while n > 0:
        n -= 1
        digits.insert(0, (n % c) + s)
        n //= c
    return digits


def _sc_encode(r: int, s: int) -> bytes:
    """Encode r as a (s,256−s)-dense codeword (big-endian byte order)."""
    return bytes(_sc_symbols(r, s, 8))


def _encode_ranks_dense(
    ranks: list[int],
    s: int,
    k_bits: int,
    max_rank: int | None,
) -> tuple[bytes, list[int]]:
    """Dense encoding; max_rank is ignored (no escape mechanism)."""
    if k_bits == 8:
        out = bytearray()
        for rank in ranks:
            out.extend(_sc_encode(rank, s))
        return bytes(out), []
    else:
        writer = _BitWriter()
        for rank in ranks:
            for symbol in _sc_symbols(rank, s, k_bits):
                writer.write_bits(symbol, k_bits)
        return writer.flush(), []


def _decode_ranks_dense(
    rank_data: bytes | bytearray,
    count: int,
    s: int,
    k_bits: int,
) -> list[int]:
    if k_bits == 8:
        c = 256 - s
        ranks: list[int] = []
        pos = 0
        while len(ranks) < count:
            n = 0
            while True:
                b = rank_data[pos]; pos += 1
                if b < s:
                    n = n * s + b
                    break
                n = n * c + (b - s) + 1
            ranks.append(n)
        return ranks
    else:
        c = (1 << k_bits) - s
        reader = _BitReader(rank_data)
        ranks_out: list[int] = []
        while len(ranks_out) < count:
            n = 0
            while True:
                sym = 0
                for _ in range(k_bits):
                    sym = (sym << 1) | reader.read_bit()
                if sym < s:
                    n = n * s + sym
                    break
                n = n * c + (sym - s) + 1
            ranks_out.append(n)
        return ranks_out


# ====================================================
# Elias delta rank encoding / decoding
# encode r: x=r+1, b=x.bit_length()
#   write gamma(b)  [= _write_exp_golomb_k0(writer, b-1)]
#   write lower (b-1) bits of x
# ====================================================

def _encode_ranks_delta(
    ranks: list[int],
    max_rank: int | None,
) -> tuple[bytes, list[int]]:
    writer = _BitWriter()
    overflow: list[int] = []
    escape = (max_rank + 1) if max_rank is not None else None
    for rank in ranks:
        if escape is not None and rank > max_rank:
            overflow.append(rank)
            rank = escape
        x = rank + 1
        b = x.bit_length()
        _write_exp_golomb_k0(writer, b - 1)      # writes gamma(b)
        if b > 1:
            writer.write_bits(x - (1 << (b - 1)), b - 1)
    return writer.flush(), overflow


def _decode_ranks_delta(
    rank_data: bytes | bytearray,
    count: int,
    max_rank: int | None,
    overflow_values: list[int],
) -> list[int]:
    reader = _BitReader(rank_data)
    ranks: list[int] = []
    overflow_cursor = 0
    escape = (max_rank + 1) if max_rank is not None else None
    for _ in range(count):
        b = _read_exp_golomb_k0(reader) + 1      # reads gamma(b), returns b-1
        rem = 0
        for _ in range(b - 1):
            rem = (rem << 1) | reader.read_bit()
        rank = ((1 << (b - 1)) | rem) - 1
        if escape is not None and rank == escape:
            ranks.append(overflow_values[overflow_cursor])
            overflow_cursor += 1
        else:
            ranks.append(rank)
    return ranks


# ====================================================
# RLE-Golomb rank encoding / decoding
# ====================================================

def _encode_ranks_rle(
    ranks: list[int],
    max_rank: int | None,
) -> tuple[bytes, list[int]]:
    """
    Zero-run-length + exp-Golomb encoding.

    The stream is a sequence of (zero_run_len, nonzero_rank-1) pairs
    encoded with exp-Golomb, terminated by a final zero_run_len.

    Efficient when rank-0 is frequent (the run length compresses the
    implicit 1-bit-per-zero cost of plain exp-Golomb into a single symbol).
    """
    writer = _BitWriter()
    overflow: list[int] = []
    escape = max_rank if max_rank is not None else None  # stored value for escaped ranks

    run = 0
    for rank in ranks:
        if rank == 0:
            run += 1
        else:
            _write_exp_golomb_k0(writer, run)
            if max_rank is not None and rank > max_rank:
                overflow.append(rank)
                _write_exp_golomb_k0(writer, escape)  # escape marker = max_rank (as rank-1 = max_rank)
            else:
                _write_exp_golomb_k0(writer, rank - 1)
            run = 0
    _write_exp_golomb_k0(writer, run)  # trailing zero run (may be 0)

    return writer.flush(), overflow


def _decode_ranks_rle(
    rank_data: bytes | bytearray,
    count: int,
    max_rank: int | None,
    overflow_values: list[int],
) -> list[int]:
    reader = _BitReader(rank_data)
    ranks: list[int] = []
    overflow_cursor = 0

    while len(ranks) < count:
        z = _read_exp_golomb_k0(reader)
        for _ in range(z):
            ranks.append(0)
        if len(ranks) >= count:
            break
        v = _read_exp_golomb_k0(reader)
        if max_rank is not None and v == max_rank:
            ranks.append(overflow_values[overflow_cursor])
            overflow_cursor += 1
        else:
            ranks.append(v + 1)

    return ranks


# ====================================================
# Two-stream rank encoding / decoding
# ====================================================

def _encode_ranks_twostream(
    ranks: list[int],
    max_rank: int | None,
) -> tuple[bytes, list[int]]:
    """
    Separates the rank stream into two independent bit streams:

    Stream A: one flag bit per token (0 = rank is zero, 1 = rank is non-zero).
              Packed MSB-first. Lets the outer compressor exploit the run
              structure of the zero flags independently.
    Stream B: exp-Golomb(rank-1) for each non-zero rank, bit-packed.

    Layout inside rank_bytes:
      varint   : len(stream_A) in bytes
      bytes    : stream_A
      bytes    : stream_B
    """
    overflow: list[int] = []
    flag_writer = _BitWriter()
    val_writer  = _BitWriter()

    for rank in ranks:
        if rank == 0:
            flag_writer.write_bit(0)
        else:
            flag_writer.write_bit(1)
            if max_rank is not None and rank > max_rank:
                overflow.append(rank)
                _write_exp_golomb_k0(val_writer, max_rank)  # escape marker
            else:
                _write_exp_golomb_k0(val_writer, rank - 1)

    stream_a = flag_writer.flush()
    stream_b  = val_writer.flush()

    out = bytearray()
    out.extend(_encode_varint(len(stream_a)))
    out.extend(stream_a)
    out.extend(stream_b)
    return bytes(out), overflow


def _decode_ranks_twostream(
    rank_data: bytes | bytearray,
    count: int,
    max_rank: int | None,
    overflow_values: list[int],
) -> list[int]:
    stream_a_len, pos = _decode_varint(rank_data, 0)
    stream_a = rank_data[pos:pos + stream_a_len]
    stream_b = rank_data[pos + stream_a_len:]

    flag_reader = _BitReader(stream_a)
    val_reader  = _BitReader(stream_b)
    ranks: list[int] = []
    overflow_cursor = 0

    for _ in range(count):
        if flag_reader.read_bit() == 0:
            ranks.append(0)
        else:
            v = _read_exp_golomb_k0(val_reader)
            if max_rank is not None and v == max_rank:
                ranks.append(overflow_values[overflow_cursor])
                overflow_cursor += 1
            else:
                ranks.append(v + 1)

    return ranks


# ====================================================
# Varint rank encoding / decoding (v5)
# ====================================================

def _encode_ranks_varint(
    ranks: list[int],
    max_rank: int | None,
) -> tuple[bytes, list[int]]:
    """
    Encode ranks as LEB128 varints (byte-aligned).

    Returns (rank_bytes, overflow_values).  When max_rank is set, ranks above
    the threshold are replaced by an escape symbol (max_rank + 1) and their
    true values are appended to the overflow list, identical in structure to
    the exp-Golomb escape mechanism.

    With max_rank ≤ 126 every symbol (including the escape) fits in a single
    byte, producing a pure byte sequence that outer compressors (zstd, lzma)
    can entropy-code directly.
    """
    out = bytearray()
    overflow: list[int] = []
    if max_rank is not None:
        escape = max_rank + 1
        for rank in ranks:
            if rank <= max_rank:
                out.extend(_encode_varint(rank))
            else:
                out.extend(_encode_varint(escape))
                overflow.append(rank)
    else:
        for rank in ranks:
            out.extend(_encode_varint(rank))
    return bytes(out), overflow


def _decode_ranks_varint(
    rank_data: bytes | bytearray,
    count: int,
    max_rank: int | None,
    overflow_values: list[int],
) -> list[int]:
    """Decode LEB128 varint-encoded ranks, substituting overflow values for escapes."""
    ranks: list[int] = []
    pos = 0
    overflow_cursor = 0
    escape = (max_rank + 1) if max_rank is not None else None
    while len(ranks) < count:
        value, pos = _decode_varint(rank_data, pos)
        if escape is not None and value == escape:
            ranks.append(overflow_values[overflow_cursor])
            overflow_cursor += 1
        else:
            ranks.append(value)
    return ranks


# ====================================================
# Auto max-rank optimization
# ====================================================

def eg_bits(n: int) -> int:
    """Bits to encode n with exp-Golomb k=0."""
    return 2 * (n + 1).bit_length() - 1


def _vb(n: int) -> int:
    """Bytes to encode n as LEB128 varint."""
    return 1 if n == 0 else (n.bit_length() + 6) // 7


def _rank_direct_bits(rank: int, encoding: str, enc_param: int, enc_param2: int = 0) -> int:
    """Bit cost to encode a single non-zero rank in the main stream (no escape)."""
    if encoding == "expgolomb":
        return eg_bits(rank)
    if encoding == "varint":
        return _vb(rank) * 8
    if encoding == "rice":
        return (rank >> enc_param) + 1 + enc_param
    if encoding == "rle":
        return eg_bits(rank - 1)
    if encoding == "twostream":
        return 1 + eg_bits(rank - 1)
    if encoding == "egk":
        q = rank >> enc_param
        return eg_bits(q) + enc_param    # gamma(q+1) bits + k bits for remainder
    if encoding == "zeta":
        k = enc_param
        x = rank + 1
        h = (x.bit_length() - 1) // k
        offset = x - (1 << (k * h))
        threshold = 1 << (k * h)
        s = k * (h + 1)
        return (h + 1) + (s - 1 if offset < threshold else s)
    if encoding == "dense":
        k_bits = enc_param2 if enc_param2 != 0 else 8
        return _sc_symbol_len(rank, enc_param, k_bits) * k_bits
    if encoding == "delta":
        x = rank + 1
        b = x.bit_length()
        return eg_bits(b - 1) + (b - 1)   # gamma(b) + (b-1) bits
    return eg_bits(rank)


def _escape_bits(M: int, encoding: str, enc_param: int, enc_param2: int = 0) -> int:
    """Bit cost of the escape symbol written in the main stream when max_rank = M."""
    if encoding == "expgolomb":
        return eg_bits(M + 1)
    if encoding == "varint":
        return _vb(M + 1) * 8
    if encoding == "rice":
        return ((M + 1) >> enc_param) + 1 + enc_param
    if encoding == "rle":
        return eg_bits(M)
    if encoding == "twostream":
        return 1 + eg_bits(M)
    if encoding == "egk":
        q = (M + 1) >> enc_param
        return eg_bits(q) + enc_param
    if encoding == "zeta":
        return _rank_direct_bits(M + 1, "zeta", enc_param, enc_param2)
    if encoding == "dense":
        k_bits = enc_param2 if enc_param2 != 0 else 8
        return _sc_symbol_len(M + 1, enc_param, k_bits) * k_bits
    if encoding == "delta":
        return _rank_direct_bits(M + 1, "delta", enc_param, enc_param2)
    return eg_bits(M + 1)


def find_optimal_max_rank(
    ranks: list[int],
    encoding: str = "expgolomb",
    enc_param: int = 0,
    enc_param2: int = 0,
    token_ids: list[int] | None = None,
) -> int | None:
    """
    Find the max_rank threshold that minimises the estimated total bit cost of
    the main rank stream plus the overflow section.

    Only non-zero ranks are candidates for overflow; zero-rank costs are fixed
    regardless of the threshold. Candidate thresholds are exactly the unique
    non-zero rank values present in the data, so the scan is O(U) after an
    O(U log U) sort (U = number of unique non-zero rank values).

    When ``token_ids`` is provided (same length as ``ranks``), overflow cost is
    computed as varint(token_id) per token (v12+ format).  Otherwise the legacy
    rank-offset cost varint(rank - M - 1) is used.

    Returns None if no threshold improves on encoding all ranks directly.
    """
    from collections import Counter

    # Build rank → list[token_id] mapping when token_ids are provided.
    rank_to_tids: dict[int, list[int]] | None = None
    if token_ids is not None:
        rank_to_tids = {}
        for r, t in zip(ranks, token_ids):
            if r > 0:
                rank_to_tids.setdefault(r, []).append(t)

    hist = {r: c for r, c in Counter(ranks).items() if r > 0}
    if not hist:
        return None

    unique = sorted(hist)
    if len(unique) == 1:
        return None  # single non-zero value: no split point exists

    baseline = sum(c * _rank_direct_bits(r, encoding, enc_param, enc_param2) for r, c in hist.items())

    # Precompute suffix count (index i → total overflow tokens if threshold < unique[i])
    n = len(unique)
    suf_count = [0] * (n + 1)
    for i in range(n - 1, -1, -1):
        suf_count[i] = suf_count[i + 1] + hist[unique[i]]

    # Precompute suffix overflow cost when using token_id encoding (v12+).
    # Cost per token = varint_len(token_id) × 8 bits, independent of threshold M.
    if rank_to_tids is not None:
        suf_tid_cost = [0] * (n + 1)
        for i in range(n - 1, -1, -1):
            r = unique[i]
            tid_cost = sum(_vb(t) * 8 for t in rank_to_tids.get(r, []))
            suf_tid_cost[i] = suf_tid_cost[i + 1] + tid_cost
    else:
        suf_tid_cost = None

    best = baseline
    best_M = None
    prefix_direct = 0

    for i, M in enumerate(unique[:-1]):
        prefix_direct += hist[M] * _rank_direct_bits(M, encoding, enc_param, enc_param2)
        j = i + 1
        cnt = suf_count[j]
        if suf_tid_cost is not None:
            # v12+: overflow cost uses varint(token_id), independent of M.
            overflow_cost = suf_tid_cost[j]
        else:
            # Legacy: offset encoding varint(rank - M - 1), depends on M.
            overflow_cost = sum(
                hist[unique[k]] * _vb(unique[k] - M - 1) * 8
                for k in range(j, n)
            )
        total = (
            prefix_direct
            + cnt * _escape_bits(M, encoding, enc_param, enc_param2)
            + overflow_cost
            + _vb(cnt) * 8          # varint for the overflow_count field
        )
        if total < best:
            best = total
            best_M = M

    return best_M


def find_optimal_eg_k(ranks: list[int], max_rank: int | None = None) -> int:
    """Return k in [0,20] minimising total EGK bit cost."""
    effective = [r for r in ranks if max_rank is None or r <= max_rank]
    if not effective:
        return 0
    best_k, best_cost = 0, float('inf')
    for k in range(21):
        cost = sum(_rank_direct_bits(r, "egk", k) for r in effective)
        if cost < best_cost:
            best_cost, best_k = cost, k
    return best_k


def find_optimal_zeta_k(ranks: list[int], max_rank: int | None = None) -> int:
    """Return k in [1,20] minimising total zeta bit cost."""
    effective = [r for r in ranks if max_rank is None or r <= max_rank]
    if not effective:
        return 1
    best_k, best_cost = 1, float('inf')
    for k in range(1, 21):
        cost = sum(_rank_direct_bits(r, "zeta", k) for r in effective)
        if cost < best_cost:
            best_cost, best_k = cost, k
    return best_k


def find_optimal_sc_s(ranks: list[int]) -> int:
    """Return s in [1,254] minimising total symbol cost of (s,256-s)-dense encoding."""
    if not ranks:
        return 128
    best_s, best_cost = 128, float('inf')
    for s in range(1, 255):
        cost = sum(_sc_symbol_len(r, s) for r in ranks)
        if cost < best_cost:
            best_cost, best_s = cost, s
    return best_s


def find_optimal_dense(
    ranks: list[int],
    *,
    k: int | None = None,
    s: int | None = None,
    c: int | None = None,
) -> tuple[int, int]:
    """
    Return (k_bits, s) minimising total bit cost of (s, 2^k_bits − s)-dense encoding.

    Rules:
    - k fixed, s and c free → scan all s ∈ [1, 2^k−1]
    - s fixed, k free → for each k in {1..8} where 2^k > s, c = 2^k−s
    - c fixed, k free → for each k in {1..8} where 2^k > c, s = 2^k−c
    - all free → 2-D scan of all valid (k, s) pairs
    """
    if not ranks:
        return (8, 128)

    def cost(k_bits: int, s_val: int) -> int:
        return sum(_sc_symbol_len(r, s_val, k_bits) * k_bits for r in ranks)

    k_range = [k] if k is not None else range(1, 9)
    best_k_bits, best_s, best_cost = 8, 128, float('inf')

    for k_bits in k_range:
        alphabet = 1 << k_bits
        if s is not None and c is not None:
            candidates = [s] if s + c == alphabet else []
        elif s is not None:
            candidates = [s] if 1 <= s < alphabet else []
        elif c is not None:
            s_val = alphabet - c
            candidates = [s_val] if 1 <= s_val < alphabet else []
        else:
            candidates = range(1, alphabet)

        for s_val in candidates:
            ct = cost(k_bits, s_val)
            if ct < best_cost:
                best_cost, best_k_bits, best_s = ct, k_bits, s_val

    return (best_k_bits, best_s)


def find_optimal_rice_k(ranks: list[int], max_rank: int | None = None) -> int:
    """Return k in [0,20] minimising total Rice bit cost."""
    effective = [r for r in ranks if max_rank is None or r <= max_rank]
    if not effective:
        return 0
    best_k, best_cost = 0, float('inf')
    for k in range(21):
        cost = sum((r >> k) + 1 + k for r in effective)
        if cost < best_cost:
            best_cost, best_k = cost, k
    return best_k


def find_optimal_enc_param(ranks: list[int], encoding: str) -> int:
    """Return optimal enc_param for the given encoding by scanning candidates."""
    if encoding == "rice":
        return find_optimal_rice_k(ranks)
    if encoding == "egk":
        return find_optimal_eg_k(ranks)
    if encoding == "zeta":
        return find_optimal_zeta_k(ranks)
    if encoding == "dense":
        return find_optimal_sc_s(ranks)
    return 0
