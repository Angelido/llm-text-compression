import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from formats.llm_file_format import encode_window_payload, decode_window_payload, RANK_ENCODING_REGISTRY


def _roundtrip(ranks, k, max_rank=None):
    vis_ids, vis_pos = [10, 20], [0, 1]
    wlen = len(vis_pos) + len(ranks)
    payload = encode_window_payload(vis_ids, ranks, max_rank=max_rank, rank_encoding="zeta", enc_param=k)
    window, _, _ = decode_window_payload(payload, vis_pos, wlen, max_rank=max_rank, rank_encoding="zeta", enc_param=k,
                                      overflow_offset=max_rank is not None)
    cpos = sorted(p for p in range(wlen) if p not in {0, 1})
    return [window[p] for p in cpos]


def test_registry():
    assert RANK_ENCODING_REGISTRY.get("zeta") == 6


def test_k1_same_as_expgolomb():
    ranks = [0, 1, 2, 3, 7, 15, 100]
    vis = [10, 20]
    p_eg = encode_window_payload(vis, ranks, rank_encoding="expgolomb", enc_param=0)
    p_z1 = encode_window_payload(vis, ranks, rank_encoding="zeta",      enc_param=1)
    assert p_eg == p_z1


def test_roundtrip_k2():
    assert _roundtrip(list(range(50)), k=2) == list(range(50))

def test_roundtrip_k3():
    ranks = [0, 1, 2, 3, 7, 8, 26, 63, 64, 215]
    assert _roundtrip(ranks, k=3) == ranks

def test_roundtrip_with_max_rank():
    ranks = [0, 1, 5, 200, 1000, 3]
    assert _roundtrip(ranks, k=2, max_rank=50) == ranks

def test_roundtrip_empty():
    assert _roundtrip([], k=2) == []

def test_specific_values_k2():
    # spot-check individual values roundtrip cleanly for k=2
    for r in [0, 1, 2, 3, 4, 5, 6, 7, 8, 15, 26, 63]:
        assert _roundtrip([r], k=2) == [r], f"failed for r={r}"

def test_find_optimal_zeta_k():
    from coders.rank_coders import find_optimal_zeta_k
    k = find_optimal_zeta_k(list(range(100)))
    assert isinstance(k, int) and 1 <= k <= 20
