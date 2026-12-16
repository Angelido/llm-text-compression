import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from formats.llm_file_format import encode_window_payload, decode_window_payload
from coders.rank_coders import _sc_symbols, _sc_symbol_len, _sc_encode, find_optimal_dense


def _roundtrip_k(ranks, s, k_bits, max_rank=None):
    vis_ids, vis_pos = [55, 66], [0, 1]
    wlen = len(vis_pos) + len(ranks)
    payload = encode_window_payload(
        vis_ids, ranks, max_rank=max_rank,
        rank_encoding="dense", enc_param=s, enc_param2=k_bits,
    )
    window, _, _ = decode_window_payload(
        payload, vis_pos, wlen,
        max_rank=max_rank, rank_encoding="dense",
        enc_param=s, enc_param2=k_bits,
    )
    cpos = sorted(p for p in range(wlen) if p not in {0, 1})
    return [window[p] for p in cpos]


def test_sc_symbols_k8_matches_sc_encode():
    # For k=8, _sc_symbols should return same integers as bytes from _sc_encode
    for r in [0, 1, 127, 128, 255, 1000]:
        assert _sc_symbols(r, 128, 8) == list(_sc_encode(r, 128))


def test_sc_symbols_k3_spot_check():
    # k=3, s=2, c=6: r=5
    # r=5: 5%2=1 (stop), n=5//2=2; n-1=1: (1%6)+2=3 (continuer), n=1//6=0
    # Big-endian: [3, 1]
    assert _sc_symbols(5, 2, 3) == [3, 1]


def test_sc_symbols_k3_small_r():
    # r < s: single stop symbol
    assert _sc_symbols(1, 2, 3) == [1]
    assert _sc_symbols(0, 2, 3) == [0]


def test_sc_symbol_len_k8_backward_compat():
    # Should match old _sc_byte_len formula
    assert _sc_symbol_len(0, 128)   == 1
    assert _sc_symbol_len(127, 128) == 1
    assert _sc_symbol_len(128, 128) == 2


def test_sc_symbol_len_k3():
    # k=3, s=2, c=6; r=5 → 2 symbols
    assert _sc_symbol_len(5, 2, 3) == 2
    # r=1 (< s=2) → 1 symbol
    assert _sc_symbol_len(1, 2, 3) == 1


def test_roundtrip_k3_s2():
    ranks = [0, 1, 2, 5, 10, 50, 100]
    assert _roundtrip_k(ranks, s=2, k_bits=3) == ranks


def test_roundtrip_k4_s8():
    ranks = list(range(40))
    assert _roundtrip_k(ranks, s=8, k_bits=4) == ranks


def test_roundtrip_k1_s1():
    # k=1 → alphabet {0,1}; s=1, c=1
    ranks = [0, 1, 2, 3, 4, 7]
    assert _roundtrip_k(ranks, s=1, k_bits=1) == ranks


def test_roundtrip_k8_backward_compat():
    # enc_param2=8 should behave identically to enc_param2=0 (both mean k_bits=8)
    ranks = [0, 1, 127, 128, 1000]
    r8 = _roundtrip_k(ranks, s=128, k_bits=8)
    assert r8 == ranks


def test_roundtrip_empty_k3():
    assert _roundtrip_k([], s=2, k_bits=3) == []


def test_find_optimal_dense_empty():
    k, s = find_optimal_dense([])
    assert k == 8 and s == 128


def test_find_optimal_dense_k_fixed():
    ranks = list(range(100))
    k, s = find_optimal_dense(ranks, k=8)
    assert k == 8 and 1 <= s <= 255


def test_find_optimal_dense_s_fixed():
    ranks = list(range(100))
    k, s = find_optimal_dense(ranks, s=2)
    assert 1 <= k <= 8 and s == 2


def test_find_optimal_dense_c_fixed():
    ranks = list(range(100))
    k, s = find_optimal_dense(ranks, c=2)
    assert 1 <= k <= 8 and (1 << k) - s == 2


def test_find_optimal_dense_2d():
    ranks = list(range(200))
    k, s = find_optimal_dense(ranks)
    assert 1 <= k <= 8 and 1 <= s < (1 << k)


def test_find_optimal_dense_k8_matches_find_optimal_sc_s():
    from coders.rank_coders import find_optimal_sc_s
    ranks = list(range(100))
    k, s = find_optimal_dense(ranks, k=8)
    assert k == 8
    assert s == find_optimal_sc_s(ranks)
