"""
Tests for rebuild_scheduled_windows_for_rank_reconstruction.

Covers: basic visible/compressed split, all-compressed, all-visible,
overflow_maps (v12+), large window consistency, error paths.
"""
import pytest
import torch

from pipeline.decompress import rebuild_scheduled_windows_for_rank_reconstruction as rebuild


# ── helpers ───────────────────────────────────────────────────────────────────

def _run(encoded_windows, window_lengths, vis_per_window,
         placeholder=0, overflow_maps=None):
    return rebuild(
        encoded_windows=encoded_windows,
        window_lengths=window_lengths,
        visible_positions_per_window=vis_per_window,
        placeholder_token_id=placeholder,
        overflow_maps=overflow_maps,
    )


# ── basic correctness ─────────────────────────────────────────────────────────

def test_basic_split():
    """Visible positions get token IDs; compressed positions get placeholder + extracted ranks."""
    # window: [tok0, tok1, tok2, tok3, tok4]
    # visible: pos 0,2 → token IDs 10, 30
    # compressed: pos 1,3,4 → ranks 5, 2, 9
    encoded = [10, 5, 30, 2, 9]
    wins, cpos, cranks = _run([encoded], [5], [[0, 2]])

    assert len(wins) == 1
    w = wins[0]
    assert w.shape == (1, 5)
    assert w[0, 0].item() == 10    # visible
    assert w[0, 2].item() == 30    # visible
    assert w[0, 1].item() == 0     # placeholder
    assert w[0, 3].item() == 0     # placeholder
    assert w[0, 4].item() == 0     # placeholder

    assert cpos[0] == [1, 3, 4]
    assert cranks[0] == [5, 2, 9]


def test_all_compressed():
    """No visible positions: entire window is compressed (BOS-prefix full-mask mode)."""
    encoded = [7, 3, 11, 0]
    wins, cpos, cranks = _run([encoded], [4], [[]])

    w = wins[0]
    assert w.shape == (1, 4)
    assert all(w[0, p].item() == 0 for p in range(4))  # all placeholder
    assert cpos[0] == [0, 1, 2, 3]
    assert cranks[0] == [7, 3, 11, 0]


def test_all_visible():
    """All positions visible: no compressed positions, no ranks."""
    encoded = [100, 200, 300]
    wins, cpos, cranks = _run([encoded], [3], [[0, 1, 2]])

    w = wins[0]
    assert w[0, 0].item() == 100
    assert w[0, 1].item() == 200
    assert w[0, 2].item() == 300
    assert cpos[0] == []
    assert cranks[0] == []


def test_placeholder_value():
    """Custom placeholder propagates to compressed positions."""
    encoded = [999, 7, 888]
    wins, cpos, cranks = _run([encoded], [3], [[0, 2]], placeholder=42)
    assert wins[0][0, 1].item() == 42


def test_duplicate_visible_positions_deduplicated():
    """Duplicate visible positions are silently deduplicated."""
    encoded = [10, 5, 30]
    wins, cpos, cranks = _run([encoded], [3], [[0, 0, 2]])
    assert cpos[0] == [1]
    assert cranks[0] == [5]


# ── overflow_maps (v12+) ──────────────────────────────────────────────────────

def test_overflow_maps_fills_and_excludes():
    """Overflow positions get pre-filled token_ids and appear in compressed lists with rank=-1."""
    # pos 0: visible (token 10)
    # pos 1: overflow (token_id 15234, rank sentinel 101 in encoded_window)
    # pos 2: compressed normal (rank 3)
    encoded = [10, 101, 3]
    overflow_maps = [{1: 15234}]
    wins, cpos, cranks = _run([encoded], [3], [[0]], overflow_maps=overflow_maps)

    w = wins[0]
    assert w[0, 0].item() == 10       # visible
    assert w[0, 1].item() == 15234    # overflow pre-filled
    assert w[0, 2].item() == 0        # placeholder

    # Overflow position kept in schedule with rank=-1 sentinel (uniform schedule length).
    assert cpos[0] == [1, 2]
    assert cranks[0] == [-1, 3]


def test_overflow_maps_empty_dict():
    """Empty overflow dict behaves identically to no overflow_maps."""
    encoded = [10, 5, 30]
    wins1, cpos1, cr1 = _run([encoded], [3], [[0, 2]])
    wins2, cpos2, cr2 = _run([encoded], [3], [[0, 2]], overflow_maps=[{}])
    assert cpos1 == cpos2
    assert cr1 == cr2
    assert wins1[0].tolist() == wins2[0].tolist()


def test_overflow_maps_none_vs_all_empty():
    """overflow_maps=None and overflow_maps=[{}] produce identical results."""
    encoded = [10, 5, 30, 2]
    wins_a, cp_a, cr_a = _run([encoded], [4], [[0]])
    wins_b, cp_b, cr_b = _run([encoded], [4], [[0]], overflow_maps=[{}])
    assert cp_a == cp_b
    assert cr_a == cr_b


# ── multiple windows ──────────────────────────────────────────────────────────

def test_multiple_windows():
    """Processes two windows independently and returns results in order."""
    enc0 = [10, 5, 20]   # vis: [0, 2], compressed: [1] rank 5
    enc1 = [7, 3, 11, 0] # vis: [0],    compressed: [1,2,3] ranks 3,11,0

    wins, cpos, cranks = _run([enc0, enc1], [3, 4], [[0, 2], [0]])

    assert len(wins) == 2
    assert wins[0][0, 0].item() == 10
    assert wins[0][0, 2].item() == 20
    assert wins[0][0, 1].item() == 0

    assert wins[1][0, 0].item() == 7
    assert wins[1][0, 1].item() == 0

    assert cpos[0] == [1]
    assert cranks[0] == [5]

    assert cpos[1] == [1, 2, 3]
    assert cranks[1] == [3, 11, 0]


def test_multiple_windows_with_overflow():
    """Multiple windows each with their own overflow map; overflow kept in schedule as rank=-1."""
    enc0 = [10, 101, 20]  # visible: [0,2]; overflow: pos 1 → tid 999
    enc1 = [7, 3, 102]    # visible: [0];   overflow: pos 2 → tid 5555; compressed: [1]

    overflow_maps = [{1: 999}, {2: 5555}]
    wins, cpos, cranks = _run([enc0, enc1], [3, 3], [[0, 2], [0]], overflow_maps=overflow_maps)

    assert wins[0][0, 1].item() == 999
    assert cpos[0] == [1]         # overflow pos kept with rank=-1
    assert cranks[0] == [-1]

    assert wins[1][0, 2].item() == 5555
    assert cpos[1] == [1, 2]      # normal pos then overflow pos (rank=-1)
    assert cranks[1] == [3, -1]


# ── tensor properties ─────────────────────────────────────────────────────────

def test_output_tensor_shape_and_dtype():
    encoded = [10, 5, 30]
    wins, _, _ = _run([encoded], [3], [[0]])
    assert wins[0].shape == (1, 3)
    assert wins[0].dtype == torch.long


def test_compressed_positions_are_sorted():
    """Compressed positions must be in ascending order (required by the reconstruction loop)."""
    # visible: [2, 4] — unsorted input
    encoded = [1, 7, 2, 9, 3]
    wins, cpos, cranks = _run([encoded], [5], [[4, 2]])
    assert cpos[0] == sorted(cpos[0])


# ── large window consistency ──────────────────────────────────────────────────

def test_large_window_consistency():
    """Verify correctness on a large window (512 tokens, suffix masking)."""
    import random
    rng = random.Random(42)
    N = 512
    n_vis = 64  # first 64 visible (context prefix)
    visible_positions = list(range(n_vis))
    visible_set = set(visible_positions)

    encoded_window = [rng.randint(0, 31999) for _ in range(N)]
    # visible positions carry token IDs, compressed carry ranks
    for p in range(n_vis, N):
        encoded_window[p] = rng.randint(0, 999)  # small ranks

    wins, cpos, cranks = _run([encoded_window], [N], [visible_positions])

    w = wins[0]
    assert w.shape == (1, N)

    # visible positions: correct token IDs
    for p in visible_positions:
        assert w[0, p].item() == encoded_window[p]

    # compressed positions: placeholder, correct count and ranks
    assert len(cpos[0]) == N - n_vis
    assert cpos[0] == list(range(n_vis, N))
    assert cranks[0] == [encoded_window[p] for p in range(n_vis, N)]


# ── error paths ───────────────────────────────────────────────────────────────

def test_length_mismatch_raises():
    with pytest.raises(ValueError, match="same number"):
        _run([[1, 2], [3, 4]], [2], [[0], [0]])


def test_encoded_window_wrong_length_raises():
    with pytest.raises(ValueError, match="header declares length"):
        _run([[1, 2, 3]], [5], [[0]])


def test_invalid_visible_position_raises():
    with pytest.raises(ValueError, match="Invalid visible position"):
        _run([[1, 2, 3]], [3], [[0, 5]])  # pos 5 >= length 3
