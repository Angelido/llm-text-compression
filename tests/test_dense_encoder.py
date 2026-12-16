import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from formats.llm_file_format import encode_window_payload, decode_window_payload, RANK_ENCODING_REGISTRY


def _roundtrip(ranks, s, max_rank=None):
    vis_ids, vis_pos = [55, 66], [0, 1]
    wlen = len(vis_pos) + len(ranks)
    payload = encode_window_payload(vis_ids, ranks, max_rank=max_rank, rank_encoding="dense", enc_param=s)
    window, _, _ = decode_window_payload(payload, vis_pos, wlen, max_rank=max_rank, rank_encoding="dense", enc_param=s,
                                      overflow_offset=max_rank is not None)
    cpos = sorted(p for p in range(wlen) if p not in {0, 1})
    return [window[p] for p in cpos]


def test_registry():
    assert RANK_ENCODING_REGISTRY.get("dense") == 7

def test_roundtrip_s128():
    assert _roundtrip(list(range(300)), s=128) == list(range(300))

def test_roundtrip_s1():
    assert _roundtrip([0, 1, 2, 10, 100], s=1) == [0, 1, 2, 10, 100]

def test_roundtrip_s254():
    assert _roundtrip([0, 1, 253, 254, 255, 1000], s=254) == [0, 1, 253, 254, 255, 1000]

def test_roundtrip_empty():
    assert _roundtrip([], s=128) == []

def test_sc_symbol_len():
    from coders.rank_coders import _sc_symbol_len
    assert _sc_symbol_len(0, 128)   == 1
    assert _sc_symbol_len(127, 128) == 1
    assert _sc_symbol_len(128, 128) == 2

def test_sc_encode_valid_bytes():
    from coders.rank_coders import _sc_encode
    for r in [0, 1, 127, 128, 255, 1000]:
        data = _sc_encode(r, 128)
        assert data[-1] < 128                     # stop byte
        assert all(b >= 128 for b in data[:-1])   # continuer bytes

def test_no_overflow_with_max_rank():
    # dense ignores max_rank; large ranks still encode directly
    ranks = [0, 1, 999, 5000]
    assert _roundtrip(ranks, s=128, max_rank=10) == ranks

def test_find_optimal_sc_s():
    from coders.rank_coders import find_optimal_sc_s
    s = find_optimal_sc_s(list(range(100)))
    assert isinstance(s, int) and 1 <= s <= 254
