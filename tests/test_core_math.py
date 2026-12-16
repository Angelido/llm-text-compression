"""
Unit tests for the three core math functions:
  - build_suffix_compression_mask         (compress.py)
  - _compute_ranks_for_selected_positions_vectorized  (compress.py)
  - _recover_token_ids_from_ranks_vectorized          (decompress.py)

All tests use small, deterministic tensors — no model required.
"""
import pytest
import torch

from pipeline.compress import (
    build_suffix_compression_mask,
    _compute_ranks_for_selected_positions_vectorized as compute_ranks,
)
from pipeline.decompress import (
    _recover_token_ids_from_ranks_vectorized as recover_ids,
)


# ══════════════════════════════════════════════════════════════════════════════
# helpers
# ══════════════════════════════════════════════════════════════════════════════

def _logits(*values) -> torch.Tensor:
    """1-row logit matrix from a flat list of floats."""
    return torch.tensor([values], dtype=torch.float32)


def _logits_batch(rows) -> torch.Tensor:
    return torch.tensor(rows, dtype=torch.float32)


def _ids(*values) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.long)


def _ranks(*values) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.long)


def _windows(rows) -> torch.Tensor:
    return torch.zeros(len(rows), max(len(r) for r in rows), dtype=torch.long)


# ══════════════════════════════════════════════════════════════════════════════
# build_suffix_compression_mask
# ══════════════════════════════════════════════════════════════════════════════

class TestBuildSuffixCompressionMask:

    def _make(self, num_windows=1, seq_len=8, **kwargs):
        x = torch.zeros(num_windows, seq_len, dtype=torch.long)
        return build_suffix_compression_mask(x, **kwargs)

    # ── mask_ratio mode ───────────────────────────────────────────────────────

    def test_mask_ratio_half(self):
        mask = self._make(seq_len=8, mask_ratio=0.5)
        # round(8 * 0.5) = 4 → last 4 True
        assert mask.shape == (1, 8)
        assert not mask[0, :4].any()
        assert mask[0, 4:].all()

    def test_mask_ratio_quarter(self):
        mask = self._make(seq_len=8, mask_ratio=0.25)
        # round(8 * 0.25) = 2 → last 2 True
        assert not mask[0, :6].any()
        assert mask[0, 6:].all()

    def test_mask_ratio_full_clips_to_seq_len_minus_1(self):
        # mask_ratio=1.0 would mask all 8; clamped to seq_len-1=7
        mask = self._make(seq_len=8, mask_ratio=1.0)
        assert not mask[0, 0]       # first position always visible
        assert mask[0, 1:].all()

    def test_mask_ratio_tiny_clips_to_1(self):
        # round(8 * 0.01) = 0 → clamped to 1
        mask = self._make(seq_len=8, mask_ratio=0.01)
        assert mask.sum() == 1
        assert mask[0, -1]

    def test_mask_ratio_multiple_windows_broadcast(self):
        x = torch.zeros(3, 6, dtype=torch.long)
        mask = build_suffix_compression_mask(x, mask_ratio=0.5)
        assert mask.shape == (3, 6)
        # all windows get the same mask pattern
        for i in range(3):
            assert not mask[i, :3].any()
            assert mask[i, 3:].all()

    # ── context_count mode ────────────────────────────────────────────────────

    def test_context_count_basic(self):
        mask = self._make(seq_len=8, context_count=3)
        # 8 - 3 = 5 to mask → last 5 True, first 3 False
        assert not mask[0, :3].any()
        assert mask[0, 3:].all()

    def test_context_count_one(self):
        mask = self._make(seq_len=8, context_count=1)
        # 8 - 1 = 7 → clamped to seq_len-1 = 7
        assert not mask[0, 0]
        assert mask[0, 1:].all()

    def test_context_count_seq_len_minus_1(self):
        mask = self._make(seq_len=8, context_count=7)
        # 8 - 7 = 1 → last 1 True
        assert mask.sum() == 1
        assert mask[0, -1]

    def test_context_count_exceeds_seq_len_clips_to_1(self):
        mask = self._make(seq_len=4, context_count=10)
        # 4 - 10 = -6 → clamped to 1
        assert mask.sum() == 1
        assert mask[0, -1]

    # ── short sequences ───────────────────────────────────────────────────────

    def test_seq_len_1_returns_all_false(self):
        x = torch.zeros(1, 1, dtype=torch.long)
        mask = build_suffix_compression_mask(x, mask_ratio=0.9)
        assert not mask.any()

    def test_seq_len_2_masks_exactly_one(self):
        mask = self._make(seq_len=2, mask_ratio=0.9)
        assert mask.sum() == 1
        assert mask[0, 1]

    # ── error cases ───────────────────────────────────────────────────────────

    def test_both_args_raises(self):
        with pytest.raises(ValueError, match="Exactly one"):
            self._make(mask_ratio=0.5, context_count=2)

    def test_neither_arg_raises(self):
        with pytest.raises(ValueError, match="Exactly one"):
            self._make()

    def test_mask_ratio_zero_raises(self):
        with pytest.raises(ValueError, match="mask_ratio"):
            self._make(mask_ratio=0.0)

    def test_mask_ratio_negative_raises(self):
        with pytest.raises(ValueError, match="mask_ratio"):
            self._make(mask_ratio=-0.5)

    def test_wrong_ndim_raises(self):
        x = torch.zeros(8, dtype=torch.long)   # 1-D
        with pytest.raises(ValueError, match="shape"):
            build_suffix_compression_mask(x, mask_ratio=0.5)

    # ── output properties ─────────────────────────────────────────────────────

    def test_output_dtype_is_bool(self):
        mask = self._make(seq_len=8, mask_ratio=0.5)
        assert mask.dtype == torch.bool

    def test_output_shape_matches_input(self):
        x = torch.zeros(5, 12, dtype=torch.long)
        mask = build_suffix_compression_mask(x, mask_ratio=0.5)
        assert mask.shape == x.shape


# ══════════════════════════════════════════════════════════════════════════════
# _compute_ranks_for_selected_positions_vectorized
# ══════════════════════════════════════════════════════════════════════════════

class TestComputeRanks:

    # ── basic rank ordering ───────────────────────────────────────────────────

    def test_rank_0_is_highest_logit(self):
        logits = _logits(3.0, 1.0, 2.0)   # token 0 is top
        ranks = compute_ranks(logits, _ids(0))
        assert ranks[0].item() == 0

    def test_rank_1_is_second_highest(self):
        logits = _logits(3.0, 1.0, 2.0)   # order: 0 > 2 > 1
        ranks = compute_ranks(logits, _ids(2))
        assert ranks[0].item() == 1

    def test_rank_2_is_lowest(self):
        logits = _logits(3.0, 1.0, 2.0)
        ranks = compute_ranks(logits, _ids(1))
        assert ranks[0].item() == 2

    def test_single_token_vocab_always_rank_0(self):
        logits = _logits(5.0)
        ranks = compute_ranks(logits, _ids(0))
        assert ranks[0].item() == 0

    # ── tie-breaking: smaller token id wins ──────────────────────────────────

    def test_all_equal_logits_rank_by_token_id(self):
        logits = _logits_batch([[1.0, 1.0, 1.0]] * 3)
        token_ids = _ids(0, 1, 2)
        ranks = compute_ranks(logits, token_ids)
        assert ranks.tolist() == [0, 1, 2]

    def test_partial_tie_smaller_id_wins(self):
        # token 0 highest; tokens 1 and 2 tied
        logits = _logits_batch([[3.0, 1.0, 1.0]] * 2)
        ranks = compute_ranks(logits, _ids(1, 2))
        assert ranks[0].item() == 1   # token 1 wins the tie
        assert ranks[1].item() == 2   # token 2 loses

    def test_tie_at_top_smaller_id_is_rank_0(self):
        # tokens 0 and 1 tied for first; token 2 lower
        logits = _logits(2.0, 2.0, 0.0)
        assert compute_ranks(logits, _ids(0))[0].item() == 0
        assert compute_ranks(logits, _ids(1))[0].item() == 1

    # ── batch processing ──────────────────────────────────────────────────────

    def test_batch_different_ranks(self):
        # row 0: token 0 is best (rank 0)
        # row 1: token 1 is best (rank 0)
        logits = _logits_batch([
            [5.0, 1.0, 2.0],
            [1.0, 5.0, 2.0],
        ])
        ranks = compute_ranks(logits, _ids(0, 1))
        assert ranks.tolist() == [0, 0]

    def test_batch_returns_correct_individual_ranks(self):
        logits = _logits_batch([
            [3.0, 1.0, 2.0],   # order: 0, 2, 1 → token 2 is rank 1
            [1.0, 3.0, 2.0],   # order: 1, 2, 0 → token 2 is rank 1
        ])
        ranks = compute_ranks(logits, _ids(2, 2))
        assert ranks.tolist() == [1, 1]

    def test_output_dtype_is_long(self):
        logits = _logits(1.0, 2.0)
        ranks = compute_ranks(logits, _ids(0))
        assert ranks.dtype == torch.long

    def test_output_shape(self):
        logits = torch.rand(7, 100)
        token_ids = torch.randint(0, 100, (7,))
        ranks = compute_ranks(logits, token_ids)
        assert ranks.shape == (7,)

    # ── error cases ───────────────────────────────────────────────────────────

    def test_logits_wrong_ndim_raises(self):
        with pytest.raises(ValueError, match="shape"):
            compute_ranks(torch.rand(5), _ids(0))

    def test_token_ids_wrong_ndim_raises(self):
        with pytest.raises(ValueError, match="shape"):
            compute_ranks(torch.rand(3, 10), torch.rand(3, 1))

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError, match="same length"):
            compute_ranks(torch.rand(3, 10), _ids(0, 1))


# ══════════════════════════════════════════════════════════════════════════════
# _recover_token_ids_from_ranks_vectorized
# ══════════════════════════════════════════════════════════════════════════════

class TestRecoverIds:

    # ── rank-0 fast path ──────────────────────────────────────────────────────

    def test_rank_0_returns_argmax(self):
        logits = _logits(1.0, 5.0, 3.0)   # token 1 is top
        result = recover_ids(logits, _ranks(0))
        assert result[0].item() == 1

    def test_rank_0_batch(self):
        logits = _logits_batch([
            [3.0, 1.0, 2.0],   # top: token 0
            [1.0, 3.0, 2.0],   # top: token 1
        ])
        result = recover_ids(logits, _ranks(0, 0))
        assert result.tolist() == [0, 1]

    # ── argsort path (rank >= 1) ──────────────────────────────────────────────

    def test_rank_1_with_distinct_logits(self):
        logits = _logits(3.0, 1.0, 2.0)   # sorted: 0, 2, 1
        result = recover_ids(logits, _ranks(1))
        assert result[0].item() == 2   # 2nd best is token 2

    def test_rank_2_with_distinct_logits(self):
        logits = _logits(3.0, 1.0, 2.0)
        result = recover_ids(logits, _ranks(2))
        assert result[0].item() == 1   # 3rd best is token 1

    def test_small_rank_batch(self):
        logits = _logits_batch([
            [5.0, 3.0, 4.0, 1.0],   # order: 0, 2, 1, 3
            [1.0, 4.0, 2.0, 5.0],   # order: 3, 1, 2, 0
        ])
        result = recover_ids(logits, _ranks(2, 2))
        assert result[0].item() == 1   # 3rd in row 0
        assert result[1].item() == 2   # 3rd in row 1

    def test_large_rank_argsort_path(self):
        vocab = 1000
        logits = torch.arange(vocab, dtype=torch.float32).unsqueeze(0)
        # descending sort: token 999 is rank 0, token 998 is rank 1, ...
        # token 999 - r is rank r
        for r in [512, 513, 700, 999]:
            result = recover_ids(logits, _ranks(r))
            expected = vocab - 1 - r
            assert result[0].item() == expected, f"rank {r}: expected {expected}, got {result[0].item()}"

    def test_tie_breaking_small_token_id_wins(self):
        # Equal logits: compression's cumsum gives smaller token_id the lower rank.
        # recover_ids must match: among equal-logit tokens, the one with the
        # smaller token_id has the smaller rank (i.e., is "more probable").
        # logits: [1.0, 1.0, 1.0, 0.0] → tokens 0,1,2 are tied at top.
        # rank 0 → token 0 (smallest id), rank 1 → token 1, rank 2 → token 2.
        logits = torch.tensor([[1.0, 1.0, 1.0, 0.0]], dtype=torch.float32)
        assert recover_ids(logits, _ranks(0))[0].item() == 0
        assert recover_ids(logits, _ranks(1))[0].item() == 1
        assert recover_ids(logits, _ranks(2))[0].item() == 2

    # ── error cases ───────────────────────────────────────────────────────────

    def test_logits_wrong_ndim_raises(self):
        with pytest.raises(ValueError, match="shape"):
            recover_ids(torch.rand(10), _ranks(0))

    def test_ranks_wrong_ndim_raises(self):
        with pytest.raises(ValueError, match="shape"):
            recover_ids(torch.rand(3, 10), torch.zeros(3, 1, dtype=torch.long))

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError, match="same first dimension"):
            recover_ids(torch.rand(3, 10), _ranks(0, 1))

    def test_rank_out_of_bounds_raises(self):
        logits = _logits(1.0, 2.0, 3.0)   # vocab_size=3
        with pytest.raises(ValueError, match="Invalid rank"):
            recover_ids(logits, _ranks(3))   # rank 3 >= vocab_size 3

    def test_negative_rank_raises(self):
        logits = _logits(1.0, 2.0, 3.0)
        with pytest.raises(ValueError, match="Invalid rank"):
            recover_ids(logits, _ranks(-1))


# ══════════════════════════════════════════════════════════════════════════════
# Round-trip: compute_ranks ∘ recover_ids = identity
# ══════════════════════════════════════════════════════════════════════════════

class TestRoundTrip:
    """
    The composition compute_ranks(logits, recover_ids(logits, ranks)) == ranks
    and recover_ids(logits, compute_ranks(logits, token_ids)) == token_ids
    must hold for any distinct-logit distribution.

    Tests use distinct logits so tie-breaking doesn't affect correctness.
    """

    def _distinct_logits(self, n_rows: int, vocab: int, seed: int = 0) -> torch.Tensor:
        rng = torch.Generator()
        rng.manual_seed(seed)
        return torch.rand(n_rows, vocab, generator=rng) * 100.0

    def test_small_vocab_all_tokens(self):
        vocab = 8
        logits = self._distinct_logits(vocab, vocab, seed=1)
        # one row per token, each row asks for that token
        token_ids = torch.arange(vocab, dtype=torch.long)
        ranks = compute_ranks(logits, token_ids)
        recovered = recover_ids(logits, ranks)
        assert (recovered == token_ids).all()

    def test_medium_vocab_random_tokens(self):
        n, vocab = 50, 200
        logits = self._distinct_logits(n, vocab, seed=2)
        rng = torch.Generator()
        rng.manual_seed(42)
        token_ids = torch.randint(0, vocab, (n,), generator=rng)
        ranks = compute_ranks(logits, token_ids)
        recovered = recover_ids(logits, ranks)
        assert (recovered == token_ids).all()

    def test_large_ranks_argsort_path(self):
        # Force argsort path: need rank >= 512 → vocab > 512
        vocab = 1000
        n = 10
        logits = self._distinct_logits(n, vocab, seed=3)
        # Pick token_ids that will have ranks in [512, 999]
        # Sorted descending per row: token at sorted position i has rank i
        sorted_ids = logits.argsort(dim=1, descending=True)
        # Select positions 512..521
        token_ids = sorted_ids[:, 512]
        ranks = compute_ranks(logits, token_ids)
        assert (ranks >= 512).all()   # confirm we're in argsort territory
        recovered = recover_ids(logits, ranks)
        assert (recovered == token_ids).all()

    def test_rank_0_only(self):
        n, vocab = 20, 50
        logits = self._distinct_logits(n, vocab, seed=4)
        top_tokens = logits.argmax(dim=1)
        ranks = compute_ranks(logits, top_tokens)
        assert (ranks == 0).all()
        recovered = recover_ids(logits, ranks)
        assert (recovered == top_tokens).all()

    def test_single_position(self):
        vocab = 32000
        logits = self._distinct_logits(1, vocab, seed=5)
        for r in [0, 1, 100, 511, 512, 1000, 31999]:
            sorted_ids = logits.argsort(dim=1, descending=True)
            token_id = sorted_ids[0, r].unsqueeze(0)
            rank = compute_ranks(logits, token_id)
            assert rank[0].item() == r, f"compute_ranks wrong at expected rank {r}"
            recovered = recover_ids(logits, rank)
            assert recovered[0].item() == token_id[0].item(), f"recover_ids wrong at rank {r}"
