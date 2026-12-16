import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from formats.llm_file_format import encode_window_payload, decode_window_payload, RANK_ENCODING_REGISTRY


def _roundtrip(ranks, k, max_rank=None):
    vis_ids, vis_pos = [100, 200, 300], [0, 1, 2]
    wlen = len(vis_pos) + len(ranks)
    payload = encode_window_payload(vis_ids, ranks, max_rank=max_rank, rank_encoding="egk", enc_param=k)
    window, _, _ = decode_window_payload(payload, vis_pos, wlen, max_rank=max_rank, rank_encoding="egk", enc_param=k,
                                      overflow_offset=max_rank is not None)
    cpos = sorted(p for p in range(wlen) if p not in set(vis_pos))
    return [window[p] for p in cpos]


def test_registry():
    assert RANK_ENCODING_REGISTRY.get("egk") == 5


def test_k0_same_as_expgolomb():
    ranks = [0, 1, 2, 3, 7, 15, 100]
    vis = [10, 20, 30]
    p_eg  = encode_window_payload(vis, ranks, rank_encoding="expgolomb", enc_param=0)
    p_egk = encode_window_payload(vis, ranks, rank_encoding="egk",       enc_param=0)
    assert p_eg == p_egk


def test_roundtrip_k0():
    assert _roundtrip([0, 1, 2, 10, 100], k=0) == [0, 1, 2, 10, 100]

def test_roundtrip_k1():
    ranks = list(range(64))
    assert _roundtrip(ranks, k=1) == ranks

def test_roundtrip_k3():
    ranks = list(range(100))
    assert _roundtrip(ranks, k=3) == ranks

def test_roundtrip_with_max_rank():
    ranks = [0, 1, 5, 100, 200, 10]
    assert _roundtrip(ranks, k=2, max_rank=63) == ranks

def test_roundtrip_empty():
    assert _roundtrip([], k=2) == []

def test_find_optimal_eg_k():
    from coders.rank_coders import find_optimal_eg_k
    k = find_optimal_eg_k(list(range(256)))
    assert isinstance(k, int) and 0 <= k <= 20
    assert find_optimal_eg_k([0] * 100) == 0   # all-zero → k=0 minimal
