import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from formats.ac_file_format import (
    ACHeader, ACWindowData, serialize_ac_file, deserialize_ac_file,
    MAGIC_V2, MAGIC_V3,
)


def _make_header(has_seek_table: bool) -> ACHeader:
    return ACHeader(
        model_name="m", tokenizer_name="t", dtype="bfloat16",
        quantization="none", window_size=4, num_tokens_total=9,
        mask_ratio=1.0, trust_remote_code=False, batch_size=1,
        coder_type="range", has_seek_table=has_seek_table,
    )


def _make_windows() -> list[ACWindowData]:
    return [
        ACWindowData(num_tokens=3, ac_bytes=b"\x01\x02\x03", context_token_ids=[10]),
        ACWindowData(num_tokens=3, ac_bytes=b"\x04\x05\x06", context_token_ids=[20]),
        ACWindowData(num_tokens=3, ac_bytes=b"\x07\x08\x09", context_token_ids=[30]),
    ]


def test_partial_deserialize_with_seek_table():
    header = _make_header(has_seek_table=True)
    blob, _ = serialize_ac_file(header, _make_windows())
    _, partial = deserialize_ac_file(blob, window_start=1, window_end=2)
    assert len(partial) == 2
    assert partial[0].context_token_ids == [20]
    assert partial[1].ac_bytes == b"\x07\x08\x09"


def test_partial_deserialize_single_window():
    header = _make_header(has_seek_table=True)
    blob, _ = serialize_ac_file(header, _make_windows())
    _, partial = deserialize_ac_file(blob, window_start=2, window_end=2)
    assert len(partial) == 1
    assert partial[0].context_token_ids == [30]


def test_partial_deserialize_no_seek_table_fallback():
    header = _make_header(has_seek_table=False)
    blob, _ = serialize_ac_file(header, _make_windows())
    _, partial = deserialize_ac_file(blob, window_start=1, window_end=1)
    assert len(partial) == 1
    assert partial[0].context_token_ids == [20]


def test_full_deserialize_with_seek_table():
    header = _make_header(has_seek_table=True)
    blob, _ = serialize_ac_file(header, _make_windows())
    _, all_wins = deserialize_ac_file(blob)
    assert len(all_wins) == 3
    assert all_wins[0].context_token_ids == [10]


def test_partial_deserialize_window_start_zero():
    header = _make_header(has_seek_table=True)
    blob, _ = serialize_ac_file(header, _make_windows())
    _, partial = deserialize_ac_file(blob, window_start=0, window_end=1)
    assert len(partial) == 2
    assert partial[0].context_token_ids == [10]
    assert partial[1].context_token_ids == [20]


def test_ac_decompress_passes_window_range(monkeypatch):
    """
    Verify ac_decompress.py passes window_start/window_end to deserialize_ac_file
    by monkeypatching deserialize_ac_file and checking the call args.
    """
    import types
    import pipeline.ac_decompress as ac_decompress

    calls = []
    def fake_deserialize(data, window_start=0, window_end=None):
        calls.append({"window_start": window_start, "window_end": window_end})
        # Return minimal stub to avoid further processing errors
        raise RuntimeError("stop_after_call")

    monkeypatch.setattr(ac_decompress, "deserialize_ac_file", fake_deserialize)

    args = types.SimpleNamespace(
        input_path=Path("/fake/file.llmac"),
        output_path=Path("/fake/out.txt"),
        encoding="utf-8",
        device="cpu",
        show_progress=False,
        trust_remote_code=False,
        window_start=2,
        window_end=4,
    )

    # Provide a fake file to read
    import unittest.mock as mock
    with mock.patch("pathlib.Path.read_bytes", return_value=b"fakedata"):
        success, _ = ac_decompress.ac_decompress(args)

    assert not success   # fails due to RuntimeError after our call
    assert calls and calls[0]["window_start"] == 2
    assert calls[0]["window_end"] == 4
