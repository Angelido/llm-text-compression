import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from formats.ac_file_format import (
    ACHeader,
    ACWindowData,
    serialize_ac_file,
    deserialize_ac_file,
    MAGIC_V2,
    MAGIC_V3,
)


def _make_header(has_seek_table: bool = False) -> ACHeader:
    return ACHeader(
        model_name="test-model",
        tokenizer_name="test-tok",
        dtype="bfloat16",
        quantization="none",
        window_size=4,
        num_tokens_total=12,
        mask_ratio=0.75,
        trust_remote_code=False,
        batch_size=1,
        coder_type="range",
        has_seek_table=has_seek_table,
    )


def _make_windows() -> list[ACWindowData]:
    return [
        ACWindowData(num_tokens=3, ac_bytes=b"\x01\x02\x03", context_token_ids=[100]),
        ACWindowData(num_tokens=3, ac_bytes=b"\x04\x05\x06\x07", context_token_ids=[200]),
        ACWindowData(num_tokens=3, ac_bytes=b"\x08\x09", context_token_ids=[300, 301]),
    ]


def test_serialize_without_seek_table_uses_v2_magic():
    header = _make_header(has_seek_table=False)
    blob, _ = serialize_ac_file(header, _make_windows())
    assert blob[:8] == MAGIC_V2


def test_serialize_with_seek_table_uses_v3_magic():
    header = _make_header(has_seek_table=True)
    blob, _ = serialize_ac_file(header, _make_windows())
    assert blob[:8] == MAGIC_V3


def test_roundtrip_without_seek_table():
    header = _make_header(has_seek_table=False)
    windows = _make_windows()
    blob, _ = serialize_ac_file(header, windows)
    recovered_header, recovered_windows = deserialize_ac_file(blob)
    assert recovered_header.has_seek_table is False
    assert len(recovered_windows) == 3
    assert recovered_windows[0].ac_bytes == b"\x01\x02\x03"
    assert recovered_windows[1].context_token_ids == [200]
    assert recovered_windows[2].ac_bytes == b"\x08\x09"


def test_roundtrip_with_seek_table():
    header = _make_header(has_seek_table=True)
    windows = _make_windows()
    blob, _ = serialize_ac_file(header, windows)
    recovered_header, recovered_windows = deserialize_ac_file(blob)
    assert recovered_header.has_seek_table is True
    assert len(recovered_windows) == 3
    assert recovered_windows[0].ac_bytes == b"\x01\x02\x03"
    assert recovered_windows[2].ac_bytes == b"\x08\x09"


def test_partial_deserialize_window_start():
    header = _make_header(has_seek_table=True)
    windows = _make_windows()
    blob, _ = serialize_ac_file(header, windows)
    _, partial = deserialize_ac_file(blob, window_start=1, window_end=2)
    assert len(partial) == 2
    assert partial[0].context_token_ids == [200]
    assert partial[1].context_token_ids == [300, 301]


def test_partial_deserialize_fallback_without_seek_table():
    # Should still work via sequential scan (with a warning)
    header = _make_header(has_seek_table=False)
    windows = _make_windows()
    blob, _ = serialize_ac_file(header, windows)
    import warnings
    _, partial = deserialize_ac_file(blob, window_start=1, window_end=1)
    assert len(partial) == 1
    assert partial[0].context_token_ids == [200]


def test_v2_file_still_deserializes():
    # Ensure backward compat with v2 files
    header = _make_header(has_seek_table=False)
    blob, _ = serialize_ac_file(header, _make_windows())
    assert blob[:8] == MAGIC_V2
    recovered_header, recovered_windows = deserialize_ac_file(blob)
    assert len(recovered_windows) == 3
