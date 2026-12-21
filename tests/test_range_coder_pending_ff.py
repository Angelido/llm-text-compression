"""
Regression test: 0xFF bytes pending before the first cache byte.

When the very first top byte emitted by RangeEncoder is 0xFF, it is counted
in _n_ff while _cache is still -1.  Those pending 0xFF bytes must still be
written to the output (both in _emit_top_byte and in flush); otherwise the
stream loses its first byte(s) and decoding goes wrong.

This happens when the first symbol sits at the top of the CDF, e.g. a rare
token with a high id.
"""

import numpy as np

from coders.range_coder import (
    DEFAULT_TOTAL,
    RangeDecoder,
    RangeEncoder,
    decode_sequence,
    encode_sequence,
    make_cumsum,
)


def test_first_symbol_at_top_of_cdf_emits_leading_ff():
    total = DEFAULT_TOTAL
    # Two-symbol alphabet: symbol 1 owns only the last count of the CDF.
    cumsum = np.array([0, total - 1, total], dtype=np.int64)
    tokens = [1, 0, 0, 1, 0, 1, 1, 0]

    enc = RangeEncoder()
    for t in tokens:
        enc.encode(int(cumsum[t]), int(cumsum[t + 1]), total)
    data = enc.flush()

    # The stream really starts with 0xFF: this is the case being tested.
    assert data[0] == 0xFF

    dec = RangeDecoder(data)
    assert [dec.decode(cumsum, total) for _ in tokens] == tokens


def test_random_streams_starting_with_rare_high_id_token():
    rng = np.random.default_rng(0)
    vocab = 1000
    total = DEFAULT_TOTAL

    for _ in range(100):
        length = int(rng.integers(1, 200))
        cumsums = []
        for _ in range(length):
            # Random distribution where the highest id has count 1 (rare).
            w = rng.random(vocab - 1)
            counts = np.maximum(1, (w / w.sum() * (total - vocab)).astype(np.int64))
            counts = np.append(counts, 1)
            counts[0] += total - counts.sum()  # make the counts sum to total
            assert counts.min() >= 1 and counts.sum() == total
            cumsums.append(make_cumsum(counts))

        tokens = [vocab - 1] + [int(t) for t in rng.integers(0, vocab, length - 1)]

        data = encode_sequence(tokens, cumsums, total)
        assert data[0] == 0xFF
        assert decode_sequence(length, data, cumsums, total) == tokens
