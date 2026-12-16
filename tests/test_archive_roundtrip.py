"""
Integration tests for the multi-file archive format.

Tests are split into two tiers:
  - Pure format tests (no model): always runnable.
  - Model-loading tests: skipped unless torch+transformers are compatible.
    Set TEST_ARCHIVE_MODEL env var to override the default tiny model.
"""
import argparse
import os
from pathlib import Path

import pytest

# ── Environment check ─────────────────────────────────────────────────────────
_MODEL_LOADABLE = False
try:
    from transformers import AutoModelForCausalLM as _AutoModel
    _ = _AutoModel.from_pretrained  # triggers lazy-backend check in old transformers
    _MODEL_LOADABLE = True
except Exception:
    pass

_LORA_AVAILABLE = False
try:
    import peft as _peft  # noqa: F401
    _LORA_AVAILABLE = _MODEL_LOADABLE
except ImportError:
    pass

requires_model = pytest.mark.skipif(
    not _MODEL_LOADABLE,
    reason="torch+transformers not compatible in this environment",
)
requires_lora = pytest.mark.skipif(
    not _LORA_AVAILABLE,
    reason="peft not installed or torch+transformers not compatible",
)

SMALL_MODEL = os.environ.get("TEST_ARCHIVE_MODEL", "sshleifer/tiny-gpt2")


# ── Helpers ───────────────────────────────────────────────────────────────────

def _args(**kwargs) -> argparse.Namespace:
    defaults = dict(
        model_name=SMALL_MODEL,
        tokenizer_name=SMALL_MODEL,
        dtype="float32",
        device="cpu",
        quantization=None,
        batch_size=1,
        window_size=64,
        mask_ratio=1.0,
        context_tokens=None,
        # rank-specific
        rank_encoding="expgolomb",
        max_rank=None,
        enc_param=0,
        enc_param2=0,
        rice_k=0,
        eg_k=0,
        zeta_k=2,
        sc_k=8,
        sc_s=None,
        sc_c=None,
        compressor=None,
        compressor_explicitly_none=False,
        random_access=True,
        masked_tokens_block_size=64,
        show_progress=False,
        stats=False,
        compile=False,
        flash_attention=False,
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
        save_results_base_dir=None,
        trust_remote_code=False,
        extract_file=None,
        list_archive=False,
        output_dir=".",
        output_file=None,
        window_start=None,
        window_end=None,
        # AC-specific (ignored by rank pipeline via getattr defaults)
        ac_coder="rans",
        ac_total=1 << 23,
        kv=False,
    )
    defaults.update(kwargs)
    return argparse.Namespace(**defaults)


def _make_dir(tmp_path: Path, files: dict) -> Path:
    d = tmp_path / "input"
    d.mkdir()
    for rel, content in files.items():
        p = d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    return d


# ── Pure format tests (no model needed) ───────────────────────────────────────

def test_archive_compressor_rejected(tmp_path):
    """compress_archive must reject --compressor before loading any model."""
    from archive.compress import compress_archive

    input_dir = _make_dir(tmp_path, {"x.txt": "text " * 20})
    success, _ = compress_archive(_args(
        input_file=str(input_dir),
        output_file=str(tmp_path / "bad.llma"),
        compressor="zstd",
    ))
    assert not success


def test_archive_crc32_corruption_detected():
    """Corrupting a byte in an archive must raise ValueError with 'CRC'."""
    from formats.archive_file_format import (
        FileIndexEntry, serialize_archive, deserialize_archive_index,
    )

    entries = [FileIndexEntry("a.txt", 10, 10, 3, 1, 0)]
    payloads = [b"\xaa\xbb\xcc"]
    blob = serialize_archive(b'{"model":"test"}', None, entries, payloads)

    corrupted = bytearray(blob)
    corrupted[20] ^= 0xFF
    with pytest.raises(ValueError, match="CRC"):
        deserialize_archive_index(bytes(corrupted))


def test_archive_file_ordering_via_format(tmp_path):
    """File ordering in the index must follow sorted() order (pure format)."""
    from formats.archive_file_format import (
        FileIndexEntry, serialize_archive, deserialize_archive_index,
    )

    # Create index entries in unsorted order; caller must sort them first.
    # The plan mandates sorted(rglob), so we verify the binary round-trip
    # preserves whatever order serialize_archive is given.
    names = ["c.txt", "a.txt", "b.txt"]
    entries = [FileIndexEntry(n, 5, 5, 1, 1, 0) for n in sorted(names)]
    payloads = [b"\x01"] * len(entries)
    blob = serialize_archive(b'{}', None, entries, payloads)
    _, _, recovered, _ = deserialize_archive_index(blob)
    assert [e.path for e in recovered] == sorted(names)


# ── Model-loading tests ────────────────────────────────────────────────────────

@requires_model
def test_archive_binary_and_list(tmp_path):
    from archive.compress import compress_archive
    from archive.decompress import is_archive
    from formats.archive_file_format import deserialize_archive_index

    input_dir = _make_dir(tmp_path, {
        "a.txt": "Hello world from file A. " * 10,
        "b.txt": "File B has different content. " * 10,
    })
    out = tmp_path / "test.llma"
    success, _ = compress_archive(_args(input_file=str(input_dir), output_file=str(out)))
    assert success
    assert out.exists()

    data = out.read_bytes()
    assert is_archive(data)
    _, _, entries, _ = deserialize_archive_index(data)
    assert len(entries) == 2
    assert {e.path for e in entries} == {"a.txt", "b.txt"}


@requires_model
def test_archive_roundtrip_all_files(tmp_path):
    from archive.compress import compress_archive
    from archive.decompress import decompress_archive

    files = {
        "src/main.py":     "print('hello')\n" * 20,
        "tests/test_a.py": "def test_x(): pass\n" * 20,
        "README.md":       "# Project\n\nDescription.\n" * 20,
    }
    input_dir = _make_dir(tmp_path, files)
    out = tmp_path / "out.llma"
    recovered = tmp_path / "recovered"

    success, _ = compress_archive(_args(input_file=str(input_dir), output_file=str(out)))
    assert success

    success, _ = decompress_archive(_args(
        input_file=str(out),
        output_dir=str(recovered),
    ))
    assert success

    for rel, original in files.items():
        assert (recovered / rel).read_text(encoding="utf-8") == original, f"Mismatch: {rel}"


@requires_model
def test_archive_extract_by_name(tmp_path):
    from archive.compress import compress_archive
    from archive.decompress import decompress_archive

    files = {"a.txt": "AAA " * 30, "b.txt": "BBB " * 30}
    input_dir = _make_dir(tmp_path, files)
    out = tmp_path / "out.llma"
    compress_archive(_args(input_file=str(input_dir), output_file=str(out)))

    out_file = tmp_path / "extracted_a.txt"
    success, _ = decompress_archive(_args(
        input_file=str(out),
        output_file=str(out_file),
        output_dir=str(tmp_path),
        extract_file="a.txt",
    ))
    assert success
    assert out_file.read_text(encoding="utf-8") == files["a.txt"]


@requires_model
def test_archive_extract_by_index(tmp_path):
    from archive.compress import compress_archive
    from archive.decompress import decompress_archive

    files = {"a.txt": "AAA " * 30, "b.txt": "BBB " * 30}
    input_dir = _make_dir(tmp_path, files)
    out = tmp_path / "out.llma"
    compress_archive(_args(input_file=str(input_dir), output_file=str(out)))

    out_file = tmp_path / "extracted_idx0.txt"
    success, _ = decompress_archive(_args(
        input_file=str(out),
        output_file=str(out_file),
        output_dir=str(tmp_path),
        extract_file=0,  # sorted order → "a.txt"
    ))
    assert success
    assert out_file.read_text(encoding="utf-8") == files["a.txt"]


@requires_model
def test_archive_file_ordering_deterministic(tmp_path):
    from archive.compress import compress_archive
    from formats.archive_file_format import deserialize_archive_index

    files = {"c.txt": "CCC " * 20, "a.txt": "AAA " * 20, "b.txt": "BBB " * 20}
    input_dir = _make_dir(tmp_path, files)
    out = tmp_path / "order.llma"
    compress_archive(_args(input_file=str(input_dir), output_file=str(out)))

    _, _, entries, _ = deserialize_archive_index(out.read_bytes())
    assert [e.path for e in entries] == sorted(files.keys())


# ── AC archive tests ───────────────────────────────────────────────────────────

@requires_model
def test_archive_ac_roundtrip_all_files(tmp_path):
    """AC archive: compress all files, decompress, verify byte-exact recovery."""
    from archive.ac_compress import ac_compress_archive
    from archive.ac_decompress import ac_decompress_archive

    files = {
        "src/main.py":     "print('hello world')\n" * 15,
        "tests/test_a.py": "def test_foo(): pass\n" * 15,
        "README.md":       "# Project\n\nDescription text.\n" * 15,
    }
    input_dir = _make_dir(tmp_path, files)
    out = tmp_path / "test_ac.llma"
    recovered = tmp_path / "recovered"

    success, _ = ac_compress_archive(_args(
        input_file=str(input_dir), output_file=str(out),
    ))
    assert success
    assert out.exists()

    success, _ = ac_decompress_archive(_args(
        input_file=str(out), output_dir=str(recovered),
    ))
    assert success

    for rel, original in files.items():
        assert (recovered / rel).read_text(encoding="utf-8") == original, f"Mismatch: {rel}"


@requires_model
def test_archive_ac_extract_by_name(tmp_path):
    """AC archive: extract a single named file from a multi-file archive."""
    from archive.ac_compress import ac_compress_archive
    from archive.ac_decompress import ac_decompress_archive

    files = {"a.txt": "File A content here. " * 10, "b.txt": "File B content here. " * 10}
    input_dir = _make_dir(tmp_path, files)
    out = tmp_path / "out_ac.llma"
    ac_compress_archive(_args(input_file=str(input_dir), output_file=str(out)))

    out_file = tmp_path / "extracted_a.txt"
    success, _ = ac_decompress_archive(_args(
        input_file=str(out),
        output_file=str(out_file),
        output_dir=str(tmp_path),
        extract_file="a.txt",
    ))
    assert success
    assert out_file.read_text(encoding="utf-8") == files["a.txt"]


# ── Cross-file batching tests (batch_size > 1) ─────────────────────────────────
#
# Design: window_size=32 (GPT-2 ≈ 4 char/token → ~128 char per window).
# Each file is ~175 chars → 1 full window + 1 tail window.
# With batch_size > 1 and N_files > batch_size, the global pool forces
# windows from different files to share the same forward-pass batch,
# which is exactly the code path added by the cross-file batching optimization.

def _cross_file_input(n_files: int) -> dict[str, str]:
    return {
        f"f{i}.txt": f"The quick brown fox jumps over the lazy dog, file {i}. " * 4
        for i in range(n_files)
    }


@requires_model
@pytest.mark.parametrize("batch_size", [2, 4])
def test_archive_rank_cross_file_batching(tmp_path, batch_size):
    """
    Rank archive teacher-forcing: batch_size > 1 triggers cross-file batching.
    Round-trip must be byte-exact for every file.
    """
    from archive.compress import compress_archive
    from archive.decompress import decompress_archive

    files = _cross_file_input(batch_size + 1)
    input_dir = _make_dir(tmp_path, files)
    out = tmp_path / "rank_cf.llma"
    recovered = tmp_path / "recovered"

    success, _ = compress_archive(_args(
        input_file=str(input_dir), output_file=str(out),
        batch_size=batch_size, window_size=32,
    ))
    assert success

    success, _ = decompress_archive(_args(
        input_file=str(out), output_dir=str(recovered),
        batch_size=batch_size, window_size=32,
    ))
    assert success

    for rel, original in files.items():
        assert (recovered / rel).read_text(encoding="utf-8") == original, f"Mismatch: {rel}"


@requires_model
@pytest.mark.parametrize("batch_size", [2, 4])
def test_archive_ac_cross_file_batching(tmp_path, batch_size):
    """
    AC archive teacher-forcing: batch_size > 1 triggers cross-file batching.
    Round-trip must be byte-exact for every file.
    """
    from archive.ac_compress import ac_compress_archive
    from archive.ac_decompress import ac_decompress_archive

    files = _cross_file_input(batch_size + 1)
    input_dir = _make_dir(tmp_path, files)
    out = tmp_path / "ac_cf.llma"
    recovered = tmp_path / "recovered"

    success, _ = ac_compress_archive(_args(
        input_file=str(input_dir), output_file=str(out),
        batch_size=batch_size, window_size=32,
    ))
    assert success

    success, _ = ac_decompress_archive(_args(
        input_file=str(out), output_dir=str(recovered),
        batch_size=batch_size, window_size=32,
    ))
    assert success

    for rel, original in files.items():
        assert (recovered / rel).read_text(encoding="utf-8") == original, f"Mismatch: {rel}"


# ── KV-cache archive tests ─────────────────────────────────────────────────────
#
# KV mode uses per-file sequential inference (no cross-file batching).
# The round-trip must still be byte-exact; this verifies the KV path
# in both rank and AC archive pipelines.

@requires_model
def test_archive_rank_kv_roundtrip(tmp_path):
    """Rank archive with --kv: per-file KV-cache inference, byte-exact recovery."""
    from archive.compress import compress_archive
    from archive.decompress import decompress_archive

    files = {
        "a.txt": "Hello world from file A. " * 12,
        "b.txt": "File B has different content. " * 12,
    }
    input_dir = _make_dir(tmp_path, files)
    out = tmp_path / "kv_rank.llma"
    recovered = tmp_path / "recovered"

    success, _ = compress_archive(_args(
        input_file=str(input_dir), output_file=str(out), kv=True,
    ))
    assert success

    success, _ = decompress_archive(_args(
        input_file=str(out), output_dir=str(recovered),
    ))
    assert success

    for rel, original in files.items():
        assert (recovered / rel).read_text("utf-8") == original, f"Mismatch: {rel}"


@requires_model
def test_archive_ac_kv_roundtrip(tmp_path):
    """AC archive with --kv: per-file KV-cache inference, byte-exact recovery."""
    from archive.ac_compress import ac_compress_archive
    from archive.ac_decompress import ac_decompress_archive

    files = {
        "a.txt": "Hello world from file A. " * 12,
        "b.txt": "File B has different content. " * 12,
    }
    input_dir = _make_dir(tmp_path, files)
    out = tmp_path / "kv_ac.llma"
    recovered = tmp_path / "recovered"

    success, _ = ac_compress_archive(_args(
        input_file=str(input_dir), output_file=str(out), kv=True,
    ))
    assert success

    success, _ = ac_decompress_archive(_args(
        input_file=str(out), output_dir=str(recovered),
    ))
    assert success

    for rel, original in files.items():
        assert (recovered / rel).read_text("utf-8") == original, f"Mismatch: {rel}"


# ── LoRA archive tests ─────────────────────────────────────────────────────────
#
# LoRA is trained on the concatenation of all files, embedded in the archive,
# and loaded automatically by the decompressor.
# tiny-gpt2 uses "c_attn" (not "q_proj,v_proj" which is LLaMA-style).
# These tests are skipped if peft is not installed.

@requires_lora
def test_archive_rank_lora_roundtrip(tmp_path):
    """
    Rank archive with LoRA: adapter trained on input, embedded in archive,
    loaded by decompressor. Round-trip must be byte-exact.
    """
    from archive.compress import compress_archive
    from archive.decompress import decompress_archive

    files = {
        "a.txt": "Hello world from file A. " * 12,
        "b.txt": "File B has different content. " * 12,
    }
    input_dir = _make_dir(tmp_path, files)
    out = tmp_path / "lora_rank.llma"
    recovered = tmp_path / "recovered"

    success, _ = compress_archive(_args(
        input_file=str(input_dir), output_file=str(out),
        lora_train=True, lora_r=2, lora_epochs=1,
        lora_targets="c_attn",  # GPT-2 attention layer name
    ))
    assert success

    success, _ = decompress_archive(_args(
        input_file=str(out), output_dir=str(recovered),
    ))
    assert success

    for rel, original in files.items():
        assert (recovered / rel).read_text("utf-8") == original, f"Mismatch: {rel}"


@requires_lora
def test_archive_ac_lora_roundtrip(tmp_path):
    """
    AC archive with LoRA: adapter trained on input, embedded in archive,
    loaded by decompressor. Round-trip must be byte-exact.
    """
    from archive.ac_compress import ac_compress_archive
    from archive.ac_decompress import ac_decompress_archive

    files = {
        "a.txt": "Hello world from file A. " * 12,
        "b.txt": "File B has different content. " * 12,
    }
    input_dir = _make_dir(tmp_path, files)
    out = tmp_path / "lora_ac.llma"
    recovered = tmp_path / "recovered"

    success, _ = ac_compress_archive(_args(
        input_file=str(input_dir), output_file=str(out),
        lora_train=True, lora_r=2, lora_epochs=1,
        lora_targets="c_attn",
    ))
    assert success

    success, _ = ac_decompress_archive(_args(
        input_file=str(out), output_dir=str(recovered),
    ))
    assert success

    for rel, original in files.items():
        assert (recovered / rel).read_text("utf-8") == original, f"Mismatch: {rel}"


@requires_lora
def test_archive_rank_lora_kv_roundtrip(tmp_path):
    """
    Rank archive with LoRA + --kv: the two features must compose correctly.
    LoRA adapter is embedded in the archive; KV uses per-file sequential inference.
    """
    from archive.compress import compress_archive
    from archive.decompress import decompress_archive

    files = {
        "a.txt": "Hello world from file A. " * 12,
        "b.txt": "File B has different content. " * 12,
    }
    input_dir = _make_dir(tmp_path, files)
    out = tmp_path / "lora_kv_rank.llma"
    recovered = tmp_path / "recovered"

    success, _ = compress_archive(_args(
        input_file=str(input_dir), output_file=str(out),
        lora_train=True, lora_r=2, lora_epochs=1,
        lora_targets="c_attn", kv=True,
    ))
    assert success

    success, _ = decompress_archive(_args(
        input_file=str(out), output_dir=str(recovered),
    ))
    assert success

    for rel, original in files.items():
        assert (recovered / rel).read_text("utf-8") == original, f"Mismatch: {rel}"
