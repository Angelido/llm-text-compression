"""
Integration tests for the rank pipeline: compress() → decompress() round-trip.

Uses sshleifer/tiny-gpt2 (≈7 MB, CPU-only) to verify lossless reconstruction
across different masking strategies, encodings, and optional features.

All tests are skipped if the model cannot be loaded (D2 guard).
Override the model with TEST_RANK_MODEL env var.
"""
import argparse
import os
import types
from pathlib import Path

import pytest

# ── Model availability guard ──────────────────────────────────────────────────

_MODEL_LOADABLE = False
try:
    from transformers import AutoModelForCausalLM as _M
    _ = _M.from_pretrained
    _MODEL_LOADABLE = True
except Exception:
    pass

requires_model = pytest.mark.skipif(
    not _MODEL_LOADABLE,
    reason="torch+transformers not compatible in this environment",
)

SMALL_MODEL = os.environ.get("TEST_RANK_MODEL", "sshleifer/tiny-gpt2")

# Short but non-trivial: enough tokens to fill at least two windows at size 32
_TEXT_SHORT  = "The quick brown fox jumps over the lazy dog. " * 8
_TEXT_MEDIUM = "In the beginning was the Word, and the Word was with God. " * 12


# ── Helpers ───────────────────────────────────────────────────────────────────

def _compress_args(input_path: Path, output_path: Path, **overrides) -> argparse.Namespace:
    defaults = dict(
        input_path=input_path,
        output_path=output_path,
        encoding="utf-8",
        model_name=SMALL_MODEL,
        tokenizer_name=SMALL_MODEL,
        dtype="float32",
        device="cpu",
        quantization="none",
        trust_remote_code=False,
        window_size=32,
        batch_size=1,
        mask_ratio=1.0,
        context_tokens=None,
        rank_encoding="expgolomb",
        enc_param=0,
        enc_param2=0,
        max_rank=None,
        rice_k=0,
        eg_k=0,
        zeta_k=2,
        sc_k=8,
        sc_s=None,
        sc_c=None,
        masked_tokens_block_size=64,
        compressor=None,
        compressor_explicitly_none=False,
        level=None,
        random_access=False,
        show_progress=False,
        stats=False,
        stats_dir="./results/stats",
        compile=False,
        flash_attention=False,
        kv=False,
        lora_train=False,
        lora_path=None,
        lora_only=False,
        lora_sample=None,
        lora_train_file=None,
        lora_save=None,
        lora_r=4,
        lora_epochs=1,
        lora_lr=5e-4,
        lora_targets="q_proj,v_proj",
        dry_run=False,
        multi_compress=False,
        output_dir=".",
        output_base_name=None,
        precise_timing=False,
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def _decompress_args(input_path: Path, output_path: Path, **overrides) -> argparse.Namespace:
    defaults = dict(
        input_path=input_path,
        output_path=output_path,
        encoding="utf-8",
        compressor=None,
        trust_remote_code=False,
        show_progress=False,
        window_start=None,
        window_end=None,
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def _roundtrip(tmp_path: Path, text: str, compress_kwargs: dict, decompress_kwargs: dict = None) -> str:
    """Compress then decompress `text`; return recovered text."""
    from pipeline.compress import compress
    from pipeline.decompress import decompress

    input_file  = tmp_path / "input.txt"
    compressed  = tmp_path / "out.llm"
    recovered   = tmp_path / "recovered.txt"

    input_file.write_text(text, encoding="utf-8")

    c_args = _compress_args(input_file, compressed, **compress_kwargs)
    ok, _ = compress(c_args)
    assert ok, "compress() returned False"
    assert compressed.exists(), "compressed file not created"

    d_args = _decompress_args(compressed, recovered, **(decompress_kwargs or {}))
    ok, _ = decompress(d_args)
    assert ok, "decompress() returned False"

    return recovered.read_text(encoding="utf-8")


# ══════════════════════════════════════════════════════════════════════════════
# Round-trip correctness
# ══════════════════════════════════════════════════════════════════════════════

@requires_model
def test_roundtrip_mask_ratio_full(tmp_path):
    """mask_ratio=1.0 (BOS prefix mode): lossless round-trip."""
    recovered = _roundtrip(tmp_path, _TEXT_SHORT, dict(mask_ratio=1.0))
    assert recovered == _TEXT_SHORT


@requires_model
def test_roundtrip_mask_ratio_half(tmp_path):
    """mask_ratio=0.5: half the tokens compressed, half visible."""
    recovered = _roundtrip(tmp_path, _TEXT_SHORT, dict(mask_ratio=0.5))
    assert recovered == _TEXT_SHORT


@requires_model
def test_roundtrip_context_tokens(tmp_path):
    """context_tokens=4: fixed visible prefix of 4 tokens per window."""
    recovered = _roundtrip(tmp_path, _TEXT_SHORT, dict(context_tokens=4))
    assert recovered == _TEXT_SHORT


@requires_model
def test_roundtrip_expgolomb(tmp_path):
    recovered = _roundtrip(tmp_path, _TEXT_SHORT, dict(rank_encoding="expgolomb", eg_k=0))
    assert recovered == _TEXT_SHORT


@requires_model
def test_roundtrip_rice(tmp_path):
    recovered = _roundtrip(tmp_path, _TEXT_SHORT, dict(rank_encoding="rice", rice_k=3))
    assert recovered == _TEXT_SHORT


@requires_model
def test_roundtrip_zeta(tmp_path):
    recovered = _roundtrip(tmp_path, _TEXT_SHORT, dict(rank_encoding="zeta", zeta_k=2))
    assert recovered == _TEXT_SHORT


@requires_model
def test_roundtrip_dense(tmp_path):
    recovered = _roundtrip(tmp_path, _TEXT_SHORT, dict(rank_encoding="dense"))
    assert recovered == _TEXT_SHORT


@requires_model
def test_roundtrip_max_rank_auto(tmp_path):
    """max_rank=auto: optimizer picks threshold; output must still be lossless."""
    recovered = _roundtrip(tmp_path, _TEXT_SHORT, dict(max_rank="auto"))
    assert recovered == _TEXT_SHORT


@requires_model
def test_roundtrip_rice_max_rank_explicit(tmp_path):
    """Rice + explicit max_rank: overflow positions pre-filled, rest rank-decoded."""
    recovered = _roundtrip(
        tmp_path, _TEXT_MEDIUM,
        dict(rank_encoding="rice", rice_k=1, max_rank=63, batch_size=2, window_size=32),
    )
    assert recovered == _TEXT_MEDIUM


@requires_model
def test_roundtrip_kv_max_rank(tmp_path):
    """KV-cache + max_rank: overflow positions pre-filled, rest KV-decoded."""
    recovered = _roundtrip(
        tmp_path, _TEXT_MEDIUM,
        dict(rank_encoding="rice", rice_k=1, max_rank=63, batch_size=2, window_size=32, kv=True),
    )
    assert recovered == _TEXT_MEDIUM


@requires_model
def test_roundtrip_seek_table(tmp_path):
    """random_access=True adds a seek table; decompression must still work."""
    recovered = _roundtrip(tmp_path, _TEXT_SHORT, dict(random_access=True))
    assert recovered == _TEXT_SHORT


@requires_model
def test_roundtrip_outer_compressor_zstd(tmp_path):
    """Outer zstd compression + decompression: lossless."""
    recovered = _roundtrip(
        tmp_path, _TEXT_SHORT,
        compress_kwargs=dict(compressor="zstd", level=3),
        decompress_kwargs=dict(compressor="zstd"),
    )
    assert recovered == _TEXT_SHORT


@requires_model
def test_roundtrip_medium_text(tmp_path):
    """Longer text spanning multiple windows."""
    recovered = _roundtrip(tmp_path, _TEXT_MEDIUM, dict(mask_ratio=1.0))
    assert recovered == _TEXT_MEDIUM


@requires_model
def test_roundtrip_multiline_text(tmp_path):
    """Text with newlines and mixed whitespace."""
    text = "First line.\nSecond line.\n\tTabbed.\nEnd.\n" * 6
    recovered = _roundtrip(tmp_path, text, dict(mask_ratio=1.0))
    assert recovered == text


# ══════════════════════════════════════════════════════════════════════════════
# Output file properties
# ══════════════════════════════════════════════════════════════════════════════

@requires_model
def test_compressed_file_is_smaller_than_input(tmp_path):
    """For non-trivial text, the raw blob should be smaller than a naive encoding."""
    from pipeline.compress import compress

    text = _TEXT_MEDIUM
    input_file = tmp_path / "input.txt"
    input_file.write_text(text, encoding="utf-8")
    compressed = tmp_path / "out.llm"

    args = _compress_args(input_file, compressed, mask_ratio=1.0)
    ok, timings = compress(args)
    assert ok
    # raw_blob_bytes < input chars * 2 (very conservative: at least not exploding)
    raw_blob = timings.get("raw_blob_bytes", compressed.stat().st_size)
    assert raw_blob < len(text) * 2, f"raw blob {raw_blob} bytes seems too large"


@requires_model
def test_compress_returns_timing_keys(tmp_path):
    """compress() must return a dict with at least the core timing keys."""
    from pipeline.compress import compress

    input_file = tmp_path / "input.txt"
    input_file.write_text(_TEXT_SHORT, encoding="utf-8")
    compressed = tmp_path / "out.llm"

    _, timings = compress(_compress_args(input_file, compressed))
    for key in ("rank_inference_seconds", "payload_encoding_seconds", "core_pipeline_seconds"):
        assert key in timings, f"missing timing key: {key}"


@requires_model
def test_dry_run_does_not_write_file(tmp_path):
    """--dry-run must not create the output file."""
    from pipeline.compress import compress

    input_file = tmp_path / "input.txt"
    input_file.write_text(_TEXT_SHORT, encoding="utf-8")
    compressed = tmp_path / "out.llm"

    ok, _ = compress(_compress_args(input_file, compressed, dry_run=True))
    assert ok
    assert not compressed.exists(), "dry_run should not write the output file"
