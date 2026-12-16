"""Tests for compress.py helper functions extracted for archive reuse."""
import sys
import types
import unittest


def _make_args(**kwargs):
    """Minimal args namespace for _resolve_encoding_params."""
    defaults = dict(
        rank_encoding="expgolomb",
        max_rank=None,
        rice_k=0, eg_k=0, zeta_k=2,
        sc_k=8, sc_s=None, sc_c=None,
        compressor_explicitly_none=False,
    )
    defaults.update(kwargs)
    return types.SimpleNamespace(**defaults)


def test_helpers_importable():
    from pipeline.compress import _run_rank_inference, _resolve_encoding_params, _encode_payloads
    assert callable(_run_rank_inference)
    assert callable(_resolve_encoding_params)
    assert callable(_encode_payloads)


def test_resolve_encoding_params_stats_fixed_params():
    """A1: stats (rank_0_rate, mean_rank) are computed even when all params are fixed (no 'auto')."""
    from pipeline.compress import _resolve_encoding_params
    # 3 windows, visible positions leave ranks [0, 1, 2, 0, 1]
    encoded_windows = [[10, 0], [20, 1, 2], [30, 0, 1]]
    visible_positions = [[0], [0], [0]]           # pos 0 visible → compressed = pos 1..
    args = _make_args(max_rank=None, eg_k=0)      # all fixed, no "auto"
    enc_param, enc_param2, max_rank, timings = _resolve_encoding_params(
        encoded_windows, visible_positions, args
    )
    # ranks at compressed positions: [0,1,2,0,1]
    assert "rank_0_rate" in timings
    assert "mean_rank"   in timings
    assert abs(timings["rank_0_rate"] - 2/5) < 1e-9
    assert abs(timings["mean_rank"]   - 4/5) < 1e-9


def test_resolve_encoding_params_stats_auto_max_rank():
    """A1: stats match when max_rank='auto' (previously used _all_ranks path)."""
    from pipeline.compress import _resolve_encoding_params
    encoded_windows = [[10, 0], [20, 1, 2], [30, 0, 1]]
    visible_positions = [[0], [0], [0]]
    args = _make_args(max_rank="auto", eg_k=0)
    enc_param, enc_param2, max_rank, timings = _resolve_encoding_params(
        encoded_windows, visible_positions, args
    )
    assert "rank_0_rate" in timings
    assert "mean_rank"   in timings
    assert abs(timings["rank_0_rate"] - 2/5) < 1e-9
    assert abs(timings["mean_rank"]   - 4/5) < 1e-9


def test_resolve_encoding_params_no_masked_tokens():
    """Edge case: all positions visible → no compressed ranks → no stats keys."""
    from pipeline.compress import _resolve_encoding_params
    encoded_windows = [[5, 7, 3]]
    visible_positions = [[0, 1, 2]]   # all visible
    args = _make_args()
    enc_param, enc_param2, max_rank, timings = _resolve_encoding_params(
        encoded_windows, visible_positions, args
    )
    assert "rank_0_rate" not in timings
    assert "mean_rank"   not in timings


def test_resolve_encoding_params_vis_set_built_once():
    """A2: visible-position sets must not be rebuilt per inner iteration.
    Verified indirectly: result is identical across repeated calls with same input."""
    from pipeline.compress import _resolve_encoding_params
    encoded_windows = [[0, 2, 1, 0, 3]] * 10
    visible_positions = [[0, 2]] * 10   # pos 0,2 visible; 1,3,4 compressed
    args = _make_args()
    _, _, _, t1 = _resolve_encoding_params(encoded_windows, visible_positions, _make_args())
    _, _, _, t2 = _resolve_encoding_params(encoded_windows, visible_positions, _make_args())
    assert t1["rank_0_rate"] == t2["rank_0_rate"]
    assert t1["mean_rank"]   == t2["mean_rank"]


def test_encode_payloads_returns_list_of_bytes():
    from pipeline.compress import _encode_payloads
    # Single window with one rank
    encoded_windows = [[0]]
    visible_positions_per_window = [[]]  # no visible tokens
    payloads = _encode_payloads(
        encoded_windows, visible_positions_per_window,
        enc_param=0, enc_param2=0, max_rank=None, rank_encoding="expgolomb"
    )
    assert isinstance(payloads, list)
    assert len(payloads) == 1
    assert isinstance(payloads[0], bytes)
    assert len(payloads[0]) > 0
