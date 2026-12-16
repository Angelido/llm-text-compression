import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from formats.llm_file_format import encode_window_payload, decode_window_payload, RANK_ENCODING_REGISTRY


def _roundtrip(ranks, max_rank=None):
    vis_ids, vis_pos = [7, 8], [0, 1]
    wlen = len(vis_pos) + len(ranks)
    payload = encode_window_payload(vis_ids, ranks, max_rank=max_rank, rank_encoding="delta", enc_param=0)
    window, _, _ = decode_window_payload(payload, vis_pos, wlen, max_rank=max_rank, rank_encoding="delta", enc_param=0,
                                      overflow_offset=max_rank is not None)
    cpos = sorted(p for p in range(wlen) if p not in {0, 1})
    return [window[p] for p in cpos]


def test_registry():
    assert RANK_ENCODING_REGISTRY.get("delta") == 8

def test_roundtrip_small():
    assert _roundtrip(list(range(8))) == list(range(8))

def test_roundtrip_large():
    assert _roundtrip([0, 100, 500, 1000, 65535]) == [0, 100, 500, 1000, 65535]

def test_roundtrip_with_max_rank():
    ranks = [0, 1, 10, 200, 5000, 3]
    assert _roundtrip(ranks, max_rank=100) == ranks

def test_roundtrip_empty():
    assert _roundtrip([]) == []

def test_bit_costs():
    from coders.rank_coders import _rank_direct_bits
    # rank=0: x=1, b=1, gamma(1)=1 bit + 0 = 1
    assert _rank_direct_bits(0, "delta", 0) == 1
    # rank=1: x=2, b=2, gamma(2)=3 bits + 1 = 4
    assert _rank_direct_bits(1, "delta", 0) == 4
    # rank=2: x=3, b=2, gamma(2)=3 bits + 1 = 4
    assert _rank_direct_bits(2, "delta", 0) == 4
    # rank=3: x=4, b=3, gamma(3)=3 bits + 2 = 5
    assert _rank_direct_bits(3, "delta", 0) == 5
    # rank=7: x=8, b=4, gamma(4)=5 bits + 3 = 8
    assert _rank_direct_bits(7, "delta", 0) == 8
