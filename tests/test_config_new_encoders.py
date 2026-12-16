import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def _parse(extra):
    from config import build_argument_parser
    parser = build_argument_parser()
    return parser.parse_args(
        ["-C", "--model-name", "gpt2", "--input-file", "/dev/null", "--output-file", "/tmp/t.llm"] + extra
    )


def test_new_encoding_choices():
    for enc in ["egk", "zeta", "dense", "delta"]:
        assert _parse(["--rank-encoding", enc]).rank_encoding == enc


def test_rice_k_auto():
    assert _parse(["--rice-k", "auto"]).rice_k == "auto"

def test_rice_k_int():
    assert _parse(["--rice-k", "3"]).rice_k == 3

def test_eg_k_default():
    assert _parse([]).eg_k == 0

def test_eg_k_auto():
    assert _parse(["--eg-k", "auto"]).eg_k == "auto"

def test_eg_k_int():
    assert _parse(["--eg-k", "5"]).eg_k == 5

def test_zeta_k_default():
    assert _parse([]).zeta_k == 2

def test_zeta_k_auto():
    assert _parse(["--zeta-k", "auto"]).zeta_k == "auto"

def test_sc_s_default():
    assert _parse([]).sc_s is None

def test_sc_s_auto():
    assert _parse(["--sc-s", "auto"]).sc_s == "auto"

def test_find_optimal_rice_k():
    from coders.rank_coders import find_optimal_rice_k
    k = find_optimal_rice_k(list(range(200)))
    assert isinstance(k, int) and 0 <= k <= 20

def test_find_optimal_enc_param_routing():
    from coders.rank_coders import find_optimal_enc_param
    ranks = list(range(100))
    assert isinstance(find_optimal_enc_param(ranks, "rice"), int)
    assert isinstance(find_optimal_enc_param(ranks, "egk"), int)
    k = find_optimal_enc_param(ranks, "zeta")
    assert isinstance(k, int) and k >= 1
    assert isinstance(find_optimal_enc_param(ranks, "dense"), int)
    assert find_optimal_enc_param(ranks, "delta") == 0
    assert find_optimal_enc_param(ranks, "expgolomb") == 0
