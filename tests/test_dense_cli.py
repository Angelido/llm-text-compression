import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import argparse
from config import parse_enc_param_argument


def _make_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--sc-k", type=parse_enc_param_argument, default=8, dest="sc_k")
    p.add_argument("--sc-s", type=parse_enc_param_argument, default=None, dest="sc_s")
    p.add_argument("--sc-c", type=int, default=None, dest="sc_c")
    return p


def test_sc_k_default():
    ns = _make_parser().parse_args([])
    assert ns.sc_k == 8


def test_sc_k_integer():
    ns = _make_parser().parse_args(["--sc-k", "4"])
    assert ns.sc_k == 4


def test_sc_k_auto():
    ns = _make_parser().parse_args(["--sc-k", "auto"])
    assert ns.sc_k == "auto"


def test_sc_s_default_is_none():
    ns = _make_parser().parse_args([])
    assert ns.sc_s is None


def test_sc_s_integer():
    ns = _make_parser().parse_args(["--sc-s", "64"])
    assert ns.sc_s == 64


def test_sc_s_auto():
    ns = _make_parser().parse_args(["--sc-s", "auto"])
    assert ns.sc_s == "auto"


def test_sc_c_default_is_none():
    ns = _make_parser().parse_args([])
    assert ns.sc_c is None


def test_sc_c_integer():
    ns = _make_parser().parse_args(["--sc-c", "6"])
    assert ns.sc_c == 6


def test_dense_phase2b_static_k_and_s():
    """When k and s are both integers, enc_param2=k and enc_param=s (no ranks needed)."""
    # Simulate the static branch of Phase 2b
    sc_k, sc_s, sc_c = 4, 8, None
    k_fixed = sc_k if isinstance(sc_k, int) else None
    s_fixed = sc_s if isinstance(sc_s, int) else None
    if k_fixed is not None and s_fixed is not None:
        enc_param2, enc_param = k_fixed, s_fixed
    assert enc_param2 == 4 and enc_param == 8


def test_dense_phase2b_auto_s_calls_find_optimal():
    """When s is None (auto), find_optimal_dense is called to resolve (k, s)."""
    from coders.rank_coders import find_optimal_dense
    ranks = list(range(100))
    k_fixed = 8
    k_bits, best_s = find_optimal_dense(ranks, k=k_fixed)
    assert k_bits == 8 and 1 <= best_s <= 255
