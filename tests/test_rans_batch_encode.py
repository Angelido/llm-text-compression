"""
test_rans_batch_encode.py
=========================
Verifica che il nuovo path batch di RansEncoder (flush_from_batch) e
_ac_encode_window_batch_tf producano risultati identici al path originale.

Test:
  1. flush_from_batch == push()+flush() su logit non-uniformi
  2. roundtrip compress→decompress con batch_size > 1 e RANS
  3. roundtrip compress→decompress con range coder (invariato, regressione)
"""

import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import pytest
import torch

from coders.rans_coder import RansDecoder, RansEncoder
from coders.range_coder import DEFAULT_TOTAL

VOCAB   = 256
BOS_ID  = 0


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _random_probs(rng, n, vocab=VOCAB):
    """Non-uniform float64 probability rows summing to 1."""
    raw = rng.exponential(scale=1.0, size=(n, vocab)).astype(np.float64)
    return raw / raw.sum(axis=1, keepdims=True)

def _random_probs_f32(rng, n, vocab=VOCAB):
    """Float32 probs, matching the precision of PyTorch softmax outputs."""
    return _random_probs(rng, n, vocab).astype(np.float32)


# ---------------------------------------------------------------------------
# 1. flush_from_batch == push()+flush()
# ---------------------------------------------------------------------------

class TestFlushFromBatch:
    def test_identical_to_push_flush_single_stream(self):
        rng     = np.random.default_rng(42)
        nm      = 32
        probs   = _random_probs(rng, nm)
        symbols = rng.integers(0, VOCAB, size=nm, dtype=np.int32)

        # legacy path
        enc_old = RansEncoder()
        for i in range(nm):
            enc_old.push(probs[i].astype(np.float32), int(symbols[i]))
        old_bytes = enc_old.flush()

        # new path
        enc_new  = RansEncoder()
        new_bytes = enc_new.flush_from_batch(probs, symbols)

        assert old_bytes == new_bytes, (
            "flush_from_batch produced different bytes than push()+flush()"
        )

    def test_identical_multiple_streams(self):
        # Use float32 source probs — identical to PyTorch softmax output.
        # Old path: push(float32) → flush casts float32→float64 internally.
        # New path: flush_from_batch(float32.astype(float64)).
        # Both produce the same float64 matrix → identical bitstream.
        rng     = np.random.default_rng(7)
        B, nm   = 8, 64
        probs   = _random_probs_f32(rng, B * nm).reshape(B, nm, VOCAB)
        symbols = rng.integers(0, VOCAB, size=(B, nm), dtype=np.int32)

        for b in range(B):
            enc_old = RansEncoder()
            for i in range(nm):
                enc_old.push(probs[b, i], int(symbols[b, i]))
            old_bytes = enc_old.flush()

            enc_new  = RansEncoder()
            new_bytes = enc_new.flush_from_batch(probs[b].astype(np.float64), symbols[b])

            assert old_bytes == new_bytes, f"Stream {b}: bytes differ"

    def test_roundtrip_flush_from_batch(self):
        """Bytes from flush_from_batch are decodable with the same float32 probs."""
        # In production: encoder and decoder both receive float32 probs from
        # PyTorch softmax; decode() casts to float64 internally — same path.
        rng      = np.random.default_rng(99)
        nm       = 20
        probs_f32 = _random_probs_f32(rng, nm)                  # float32 source
        probs_f64 = probs_f32.astype(np.float64)                 # float64 for encoder
        symbols  = rng.integers(0, VOCAB, size=nm, dtype=np.int32)

        enc     = RansEncoder()
        data    = enc.flush_from_batch(probs_f64, symbols)
        dec     = RansDecoder(data)
        decoded = [dec.decode(probs_f32[i]) for i in range(nm)]  # float32 → float64 inside

        assert decoded == symbols.tolist()

    def test_empty(self):
        enc  = RansEncoder()
        data = enc.flush_from_batch(
            np.zeros((0, VOCAB), dtype=np.float64),
            np.array([], dtype=np.int32),
        )
        assert data == b""


# ---------------------------------------------------------------------------
# Mock model/tokenizer (reused from test_ac_attn_sdpa_roundtrip, extended)
# ---------------------------------------------------------------------------

class _Out:
    def __init__(self, logits):
        self.logits = logits
        self.past_key_values = None


class _NonUniformMockModel:
    """Returns logits that peak at token_id = position % VOCAB (non-trivial)."""
    def __call__(self, input_ids, past_key_values=None, use_cache=False):
        B, T   = input_ids.shape
        logits = torch.zeros(B, T, VOCAB)
        for t in range(T):
            logits[:, t, t % VOCAB] = 5.0  # peak at t % VOCAB
        return _Out(logits)

    def to(self, device): return self
    def eval(self):       return self


class _MockTokenizer:
    bos_token_id = BOS_ID

    def __call__(self, text, return_tensors="pt", **kwargs):
        ids = [ord(c) % VOCAB for c in text]
        out = types.SimpleNamespace()
        out.input_ids = torch.tensor([ids], dtype=torch.long)
        return out

    def decode(self, ids, skip_special_tokens=True):
        return "".join(
            chr(i) for i in ids if not (skip_special_tokens and i == BOS_ID)
        )


# ---------------------------------------------------------------------------
# 2. Full roundtrip with RANS and batch_size > 1
# ---------------------------------------------------------------------------

def _run_roundtrip(tmp_path, monkeypatch, ac_coder, batch_size, text):
    import pipeline.ac_compress  as ac_compress
    import pipeline.ac_decompress as ac_decompress

    mock_model = _NonUniformMockModel()
    mock_tok   = _MockTokenizer()

    def _fake_load(*a, **kw): return mock_tok, mock_model

    monkeypatch.setattr(ac_compress,   "select_tokenizer_and_model", _fake_load)
    monkeypatch.setattr(ac_decompress, "select_tokenizer_and_model", _fake_load)

    input_file      = tmp_path / "in.txt"
    compressed_file = tmp_path / f"out_{ac_coder}_b{batch_size}.llmac"
    output_file     = tmp_path / "out.txt"
    input_file.write_text(text, encoding="utf-8")

    c_args = types.SimpleNamespace(
        input_path=input_file, output_path=compressed_file,
        encoding="utf-8", dtype="bfloat16",
        model_name="mock", tokenizer_name="mock",
        quantization="none", trust_remote_code=False, device="cpu",
        window_size=16, batch_size=batch_size,
        mask_ratio=1.0, context_tokens=None,
        ac_total=DEFAULT_TOTAL, stats=False,
        show_progress=False, ac_coder=ac_coder, random_access=False,
    )
    ok, _ = ac_compress.ac_compress(c_args)
    assert ok, f"Compression failed (coder={ac_coder}, batch={batch_size})"

    d_args = types.SimpleNamespace(
        input_path=compressed_file, output_path=output_file,
        encoding="utf-8", device="cpu", show_progress=False,
        trust_remote_code=False, window_start=None, window_end=None,
    )
    ok, _ = ac_decompress.ac_decompress(d_args)
    assert ok, f"Decompression failed (coder={ac_coder}, batch={batch_size})"
    assert output_file.read_text(encoding="utf-8") == text


TEXT_SHORT = "hello world"
TEXT_LONG  = "abcdefghij" * 10   # 100 chars, multiple windows of size 16


@pytest.mark.parametrize("batch_size", [1, 2, 4])
def test_rans_roundtrip_batch(tmp_path, monkeypatch, batch_size):
    _run_roundtrip(tmp_path, monkeypatch, "rans", batch_size, TEXT_LONG)


@pytest.mark.parametrize("batch_size", [1, 2])
def test_range_roundtrip_batch(tmp_path, monkeypatch, batch_size):
    _run_roundtrip(tmp_path, monkeypatch, "range", batch_size, TEXT_LONG)


def test_rans_roundtrip_short(tmp_path, monkeypatch):
    """Single window (text fits in one window_size=16)."""
    _run_roundtrip(tmp_path, monkeypatch, "rans", 1, TEXT_SHORT)
