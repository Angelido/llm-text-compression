import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch

VOCAB_SIZE = 256  # one slot per ASCII byte; BOS = 0
BOS_ID = 0


class _Out:
    def __init__(self, logits, past_key_values):
        self.logits = logits
        self.past_key_values = past_key_values


class _MockModel:
    """Deterministic mock: uniform logits regardless of input or KV cache."""
    def __call__(self, input_ids, past_key_values=None, use_cache=True):
        B, T = input_ids.shape
        logits = torch.zeros(B, T, VOCAB_SIZE)  # uniform after softmax
        new_pkv = list(past_key_values or []) + [input_ids]
        return _Out(logits, new_pkv)

    def to(self, device):
        return self

    def eval(self):
        return self


class _MockTokenizer:
    bos_token_id = BOS_ID

    def __call__(self, text, return_tensors="pt", **kwargs):
        ids = [ord(c) for c in text]   # ASCII value = token ID
        out = types.SimpleNamespace()
        out.input_ids = torch.tensor([ids], dtype=torch.long)
        return out

    def decode(self, ids, skip_special_tokens=True):
        chars = []
        for i in ids:
            if skip_special_tokens and i == BOS_ID:
                continue
            chars.append(chr(i))
        return "".join(chars)


def test_ac_roundtrip_without_eager_attn(tmp_path, monkeypatch):
    """
    Full compress → decompress round-trip using a mock model loaded
    without attn_implementation="eager".  Verifies that removing the
    eager constraint does not break lossless decompression.
    """
    import pipeline.ac_compress as ac_compress
    import pipeline.ac_decompress as ac_decompress
    from coders.range_coder import DEFAULT_TOTAL

    mock_tok = _MockTokenizer()
    mock_model = _MockModel()

    def _fake_load(*args, **kwargs):
        # kwargs must NOT contain attn_implementation="eager" after the fix
        assert kwargs.get("attn_implementation") != "eager", (
            "attn_implementation='eager' must not be passed after the fix"
        )
        return mock_tok, mock_model

    monkeypatch.setattr(ac_compress, "select_tokenizer_and_model", _fake_load)
    monkeypatch.setattr(ac_decompress, "select_tokenizer_and_model", _fake_load)

    text = "hello"
    input_file = tmp_path / "input.txt"
    input_file.write_text(text, encoding="utf-8")
    compressed_file = tmp_path / "out.llmac"

    compress_args = types.SimpleNamespace(
        input_path=input_file,
        output_path=compressed_file,
        encoding="utf-8",
        dtype="bfloat16",
        model_name="mock",
        tokenizer_name="mock",
        quantization="none",
        trust_remote_code=False,
        device="cpu",
        window_size=16,
        batch_size=1,
        mask_ratio=1.0,
        context_tokens=None,
        ac_total=DEFAULT_TOTAL,
        stats=False,
        show_progress=False,
        ac_coder="rans",
        random_access=False,
    )
    success, _ = ac_compress.ac_compress(compress_args)
    assert success, "AC compression failed"
    assert compressed_file.exists()

    decompressed_file = tmp_path / "recovered.txt"
    decompress_args = types.SimpleNamespace(
        input_path=compressed_file,
        output_path=decompressed_file,
        encoding="utf-8",
        device="cpu",
        show_progress=False,
        trust_remote_code=False,
        window_start=None,
        window_end=None,
    )
    success, _ = ac_decompress.ac_decompress(decompress_args)
    assert success, "AC decompression failed"
    assert decompressed_file.read_text(encoding="utf-8") == text
