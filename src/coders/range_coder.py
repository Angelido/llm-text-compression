"""
range_coder.py — Byte-oriented integer range coder for arithmetic coding.
=========================================================================

Provides lossless arithmetic coding for sequences of symbols drawn from
arbitrary per-step probability distributions.  All arithmetic in the
encoder/decoder hot path uses Python ints (arbitrary precision); no
floating-point after the quantization step.

Design choices
--------------
- Byte-oriented (emits/reads one byte at a time during renormalization).
- Carry-safe encoder: buffers the pending non-0xFF byte and counts
  trailing 0xFF bytes so that a carry from a later symbol can be
  propagated back without modifying already-written output.
- No torch / transformers dependency: receives numpy arrays only.

Typical use (LLM-based compression)
------------------------------------
    # --- compression side ---
    counts = quantize_probs(logits)        # logits: np.ndarray [vocab_size]
    cumsum = make_cumsum(counts)

    enc = RangeEncoder()
    enc.encode(int(cumsum[token_id]), int(cumsum[token_id + 1]), DEFAULT_TOTAL)
    ...
    data = enc.flush()

    # --- decompression side ---
    dec = RangeDecoder(data)
    token_id = dec.decode(cumsum, DEFAULT_TOTAL)

Constants
---------
DEFAULT_TOTAL : int
    Default sum of integer counts (M = 2^23 = 8_388_608).
    Must be >= vocabulary size so that every symbol gets count >= 1.
    Llama-3.x has vocab_size = 32_000 << 2^23, so this is safe.
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Public constant
# ---------------------------------------------------------------------------

DEFAULT_TOTAL: int = 1 << 23  # 8_388_608; must be >= vocabulary size


# ---------------------------------------------------------------------------
# Probability quantization
# ---------------------------------------------------------------------------

def quantize_probs(
    logits_or_probs: np.ndarray,
    total: int = DEFAULT_TOTAL,
    *,
    is_probs: bool = False,
) -> np.ndarray:
    """
    Convert logits or probabilities to integer counts summing exactly to *total*.

    Every symbol is guaranteed a minimum count of 1 so that every token
    in the vocabulary can be encoded regardless of how small its probability
    is after softmax (handles numerical underflow, rare tokens, etc.).

    The "largest remainder" method distributes any residual budget after
    floor-rounding, minimising quantization error.

    Parameters
    ----------
    logits_or_probs:
        1-D array of shape [vocab_size].  Raw logits (any scale) if
        ``is_probs=False`` (default), or non-negative probabilities that
        sum to 1 if ``is_probs=True``.
    total:
        Target sum of output counts.  Must be >= vocab_size.
    is_probs:
        Skip the softmax step; treat input as probabilities directly.

    Returns
    -------
    np.ndarray[int64], shape [vocab_size]
        Integer counts with minimum value 1, summing exactly to *total*.
    """
    n = len(logits_or_probs)
    if total < n:
        raise ValueError(
            f"total ({total}) must be >= vocab_size ({n}) to guarantee "
            "a minimum count of 1 per symbol."
        )

    x = logits_or_probs.astype(np.float64)
    if not is_probs:
        x -= x.max()                 # numerical stability before exp
        probs = np.exp(x)
        probs /= probs.sum()
    else:
        probs = x                    # softmax output; skip renorm to stay bit-exact
        # Note: renormalizing (x / x.sum()) would introduce float64 sum divergence
        # between GPU and CPU, causing _quantize_intervals_gpu to produce different
        # raw = probs * total values for the same float32 input.  The softmax
        # output already sums to ≈1.0 in float32; any residual error is handled
        # by the deficit rounding step below.

    raw    = probs * total
    counts = np.maximum(np.floor(raw).astype(np.int64), 1)

    deficit = total - int(counts.sum())

    if deficit > 0:
        # Add 1 to the symbols with the largest fractional parts.
        # Use stable descending sort so tie-breaking is deterministic (lower index
        # has priority) and matches _quantize_intervals_gpu's topk tie-breaking.
        fracs = raw - np.floor(raw)
        idx   = np.argsort(-fracs, kind="stable")[:deficit]
        counts[idx] += 1

    elif deficit < 0:
        # Remove excess counts (introduced by forcing minimums to 1).
        # Stable descending sort: lower vocab index wins for equal counts.
        # This must match _quantize_intervals_gpu's sort(descending=True, stable=True).
        budget = -deficit
        idx    = np.argsort(-counts, kind="stable")
        for i in idx:
            if budget == 0:
                break
            remove     = min(int(counts[i]) - 1, budget)
            counts[i] -= remove
            budget     -= remove

    assert int(counts.sum()) == total, "quantize_probs: sum invariant violated"
    assert int(counts.min()) >= 1,     "quantize_probs: minimum-1 invariant violated"
    return counts


def make_cumsum(counts: np.ndarray) -> np.ndarray:
    """
    Build the cumulative-count array used by the range coder.

    Returns an array of length ``len(counts) + 1`` where::

        result[0]  = 0
        result[i]  = sum(counts[:i])   for i in 1..vocab_size
        result[-1] = total

    The half-open interval ``[result[s], result[s+1])`` represents symbol *s*
    in the probability model.
    """
    cum = np.zeros(len(counts) + 1, dtype=np.int64)
    np.cumsum(counts, out=cum[1:])
    return cum


def theoretical_bits(token_id: int, cumsum: np.ndarray, total: int) -> float:
    """
    Ideal bit cost of encoding *token_id* under the given distribution.

    Returns ``-log2(count / total)`` where ``count = cumsum[token_id+1] - cumsum[token_id]``.
    Useful for computing the gap between actual and theoretical compression.
    """
    count = int(cumsum[token_id + 1]) - int(cumsum[token_id])
    return float(-np.log2(count / total))


# ---------------------------------------------------------------------------
# Range encoder
# ---------------------------------------------------------------------------

class RangeEncoder:
    """
    Byte-oriented range encoder (Pasco / Schindler carry-safe variant).

    Maintains the half-open interval ``[_low, _low + _range)`` using 32-bit
    integers.  Whenever the top byte of *_low* is determined (i.e. no future
    symbol can flip it via carry), it is emitted to the output buffer.

    Carry propagation
    ~~~~~~~~~~~~~~~~~
    Adding ``step * cum_lo`` to *_low* may produce a carry bit above bit 31.
    The carry is absorbed into the most recently buffered byte: the encoder
    keeps one "cache" byte and a count of trailing 0xFF bytes, so that a
    carry transforms ``[cache, 0xFF, …, 0xFF]`` into
    ``[cache+1, 0x00, …, 0x00]`` without touching already-written output.

    Usage
    -----
    ::

        enc = RangeEncoder()
        for token_id, cumsum in zip(token_ids, cumsums):
            enc.encode(int(cumsum[token_id]), int(cumsum[token_id + 1]), total)
        data = enc.flush()
    """

    _RENORM: int = 1 << 24   # renormalize when _range drops below this

    def __init__(self) -> None:
        self._low   = 0
        self._range = 0xFFFFFFFF
        self._out   = bytearray()
        self._cache = -1      # most recent non-0xFF top byte; -1 = nothing yet
        self._n_ff  = 0       # count of 0xFF bytes after _cache

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def encode(self, cum_lo: int, cum_hi: int, total: int) -> None:
        """
        Encode one symbol occupying probability mass ``[cum_lo, cum_hi)`` out of *total*.

        Preconditions: ``0 <= cum_lo < cum_hi <= total``.

        Parameters
        ----------
        cum_lo:
            Cumulative count before the symbol (``cumsum[token_id]``).
        cum_hi:
            Cumulative count after the symbol  (``cumsum[token_id + 1]``).
        total:
            Sum of all counts for this step.
        """
        step        = self._range // total
        new_low     = self._low + step * cum_lo
        self._range = step * (cum_hi - cum_lo)

        carry     = new_low >> 32          # 0 or 1
        self._low = new_low & 0xFFFFFFFF

        if carry:
            self._propagate_carry()

        self._renormalize()

    def flush(self) -> bytes:
        """
        Finalize the stream and return the compressed bytes.

        Emits enough bytes to uniquely identify any value in the final
        interval ``[_low, _low + _range)``.  Must be called exactly once,
        after all symbols have been encoded.
        """
        # Emit 4 bytes to ensure the interval is fully specified.
        for _ in range(4):
            self._emit_top_byte()
            self._low = (self._low << 8) & 0xFFFFFFFF

        # Flush the carry buffer.  The pending 0xFF bytes are written even
        # when there is no cache byte (_cache == -1): this happens when the
        # stream starts with 0xFF, and skipping them would drop real output.
        if self._cache >= 0:
            self._out.append(self._cache)
        self._out.extend(b'\xff' * self._n_ff)

        return bytes(self._out)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _renormalize(self) -> None:
        """Shift out determined top bytes until _range >= _RENORM."""
        while self._range < self._RENORM:
            self._emit_top_byte()
            self._low   = (self._low   << 8) & 0xFFFFFFFF
            self._range = (self._range << 8)

    def _emit_top_byte(self) -> None:
        """Buffer the current top byte of _low, grouping trailing 0xFF bytes."""
        top = (self._low >> 24) & 0xFF
        if top == 0xFF:
            self._n_ff += 1
        else:
            # Write the pending 0xFF bytes even with no cache byte yet
            # (_cache == -1, stream starting with 0xFF): they are real output.
            if self._cache >= 0:
                self._out.append(self._cache)
            self._out.extend(b'\xff' * self._n_ff)
            self._cache = top
            self._n_ff  = 0

    def _propagate_carry(self) -> None:
        """
        Handle the carry bit produced when *_low* overflows 32 bits.

        Transforms the buffered ``[cache, 0xFF, …, 0xFF]`` into
        ``[cache+1, 0x00, …, 0x00]``.

        If nothing has been buffered yet (cache == -1) the carry is
        silently absorbed: this can only occur on the very first encode
        call when _low starts at 0, making a carry impossible in practice.
        """
        if self._cache >= 0:
            self._out.append((self._cache + 1) & 0xFF)
            self._out.extend(b'\x00' * self._n_ff)
            self._cache = -1
            self._n_ff  = 0


# ---------------------------------------------------------------------------
# Range decoder
# ---------------------------------------------------------------------------

class RangeDecoder:
    """
    Byte-oriented range decoder (counterpart to :class:`RangeEncoder`).

    Reads the byte stream produced by ``RangeEncoder.flush()`` and recovers
    one symbol at a time, given the same per-step cumulative-count arrays
    that were used during encoding.

    The decoder does not track *_low* explicitly; instead it maintains
    *_code*, which is initialized from the first four bytes of the stream
    and updated after each decoded symbol in exact correspondence with the
    encoder's *_low* update.

    Usage
    -----
    ::

        dec = RangeDecoder(data)
        for cumsum in cumsums:
            token_id = dec.decode(cumsum, total)
    """

    _RENORM: int = 1 << 24

    def __init__(self, data: bytes | bytearray) -> None:
        self._data  = data
        self._pos   = 0
        self._range = 0xFFFFFFFF
        # Prime the code register with the first 4 bytes.
        self._code  = 0
        for _ in range(4):
            self._code = (self._code << 8) | self._read_byte()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def decode(self, cumsum: np.ndarray, total: int) -> int:
        """
        Decode one symbol given its cumulative-count distribution.

        Parameters
        ----------
        cumsum:
            Cumulative counts from :func:`make_cumsum`.  Must be the
            **identical** array (same *total*, same per-step distribution)
            that was used when encoding the corresponding symbol.
        total:
            Sum of all counts (must match the encoder's *total*).

        Returns
        -------
        int
            Decoded symbol index (token ID in the LLM context).
        """
        step = self._range // total
        tag  = min(self._code // step, total - 1)

        # Binary search: largest s such that cumsum[s] <= tag.
        sym = int(np.searchsorted(cumsum, tag, side="right")) - 1
        sym = max(0, min(sym, len(cumsum) - 2))

        self._code  -= step * int(cumsum[sym])
        self._range  = step * int(cumsum[sym + 1] - cumsum[sym])

        # Renormalize: read bytes from the stream to keep _range >= _RENORM.
        while self._range < self._RENORM:
            self._range = (self._range << 8)
            self._code  = (self._code  << 8) | self._read_byte()

        return sym

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _read_byte(self) -> int:
        """Read the next byte from the stream; pad with 0xFF past the end."""
        if self._pos < len(self._data):
            b = self._data[self._pos]
            self._pos += 1
            return b
        return 0xFF


# ---------------------------------------------------------------------------
# Convenience wrappers
# ---------------------------------------------------------------------------

def encode_sequence(
    token_ids: list[int],
    cumsums: list[np.ndarray],
    total: int = DEFAULT_TOTAL,
) -> bytes:
    """
    Encode a sequence of token IDs given per-position cumulative distributions.

    Parameters
    ----------
    token_ids:
        Sequence of integer token IDs to compress.
    cumsums:
        One cumsum array per position, from :func:`make_cumsum`.
        ``len(cumsums)`` must equal ``len(token_ids)``.
    total:
        Sum of counts (must match what was used to build *cumsums*).

    Returns
    -------
    bytes
        Compressed byte stream.
    """
    enc = RangeEncoder()
    for tid, cs in zip(token_ids, cumsums):
        enc.encode(int(cs[tid]), int(cs[tid + 1]), total)
    return enc.flush()


def decode_sequence(
    n: int,
    data: bytes | bytearray,
    cumsums: list[np.ndarray],
    total: int = DEFAULT_TOTAL,
) -> list[int]:
    """
    Decode *n* token IDs from a compressed byte stream.

    Parameters
    ----------
    n:
        Number of tokens to decode.
    data:
        Compressed bytes from :func:`encode_sequence`.
    cumsums:
        Per-position cumulative distributions — must be identical to
        those used during encoding (same LLM, same context, same total).
    total:
        Sum of counts.

    Returns
    -------
    list[int]
        Recovered token IDs.
    """
    dec = RangeDecoder(data)
    return [dec.decode(cumsums[i], total) for i in range(n)]


# ---------------------------------------------------------------------------
# Self-test (run with:  python src/range_coder.py)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    rng   = np.random.default_rng(42)
    VOCAB = 32_000
    N     = 500
    total = DEFAULT_TOTAL

    print(f"Self-test: vocab_size={VOCAB}, tokens={N}, total=2^23")
    print()

    cumsums   : list[np.ndarray] = []
    token_ids : list[int]        = []

    for step_i in range(N):
        # Simulate a peaked LLM distribution: one token gets a large logit
        # boost so that ~60 % of the time rank-0 is selected.
        logits                            = rng.standard_normal(VOCAB).astype(np.float32)
        logits[rng.integers(VOCAB)] += 10.0   # sharp peak

        counts = quantize_probs(logits, total)
        cs     = make_cumsum(counts)

        # Sample a token proportional to counts (simulates LLM prediction).
        probs = counts.astype(np.float64) / total
        tid   = int(rng.choice(VOCAB, p=probs))

        cumsums.append(cs)
        token_ids.append(tid)

    # ── Encode ───────────────────────────────────────────────────────────────
    data = encode_sequence(token_ids, cumsums, total)

    # ── Decode ───────────────────────────────────────────────────────────────
    recovered = decode_sequence(N, data, cumsums, total)

    # ── Report ───────────────────────────────────────────────────────────────
    ok           = recovered == token_ids
    bits_actual  = len(data) * 8
    bits_theory  = sum(
        theoretical_bits(tid, cs, total)
        for tid, cs in zip(token_ids, cumsums)
    )
    overhead_pct = 100.0 * (bits_actual - bits_theory) / bits_theory

    print(f"  Lossless:    {'OK' if ok else 'FAILED'}")
    print(f"  Compressed:  {len(data)} bytes  ({bits_actual} bits)")
    print(f"  Theoretical: {bits_theory:.1f} bits  ({bits_theory/N:.2f} bits/token)")
    print(f"  Actual:      {bits_actual/N:.2f} bits/token")
    print(f"  Overhead:    {overhead_pct:+.3f}%  (vs theoretical min)")
    print()

    if not ok:
        first = next(
            i for i, (a, b) in enumerate(zip(token_ids, recovered)) if a != b
        )
        print(
            f"  MISMATCH at position {first}: "
            f"expected {token_ids[first]}, got {recovered[first]}",
            file=sys.stderr,
        )
        sys.exit(1)

    print("  All checks passed.")
