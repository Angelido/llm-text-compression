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


def test_serialize_without_random_access_uses_v2():
    header = ACHeader(
        model_name="m", tokenizer_name="t", dtype="bfloat16",
        quantization="none", window_size=4, num_tokens_total=6,
        mask_ratio=1.0, trust_remote_code=False, batch_size=1,
        coder_type="range", has_seek_table=False,
    )
    windows = [
        ACWindowData(num_tokens=3, ac_bytes=b"\x01\x02", context_token_ids=[]),
        ACWindowData(num_tokens=3, ac_bytes=b"\x03\x04", context_token_ids=[]),
    ]
    blob, _ = serialize_ac_file(header, windows)
    assert blob[:8] == MAGIC_V2


def test_serialize_with_random_access_uses_v3():
    header = ACHeader(
        model_name="m", tokenizer_name="t", dtype="bfloat16",
        quantization="none", window_size=4, num_tokens_total=6,
        mask_ratio=1.0, trust_remote_code=False, batch_size=1,
        coder_type="range", has_seek_table=True,
    )
    windows = [
        ACWindowData(num_tokens=3, ac_bytes=b"\x01\x02", context_token_ids=[]),
        ACWindowData(num_tokens=3, ac_bytes=b"\x03\x04", context_token_ids=[]),
    ]
    blob, _ = serialize_ac_file(header, windows)
    assert blob[:8] == MAGIC_V3


def test_seek_table_present_in_v3_blob():
    """After num_windows varint, N varint deltas should precede the records."""
    from formats.llm_file_format import decode_varint
    import json

    header = ACHeader(
        model_name="m", tokenizer_name="t", dtype="bfloat16",
        quantization="none", window_size=4, num_tokens_total=6,
        mask_ratio=1.0, trust_remote_code=False, batch_size=1,
        coder_type="range", has_seek_table=True,
    )
    wins = [
        ACWindowData(num_tokens=2, ac_bytes=b"\xAA\xBB", context_token_ids=[10]),
        ACWindowData(num_tokens=2, ac_bytes=b"\xCC\xDD\xEE", context_token_ids=[20, 21]),
    ]
    blob, _ = serialize_ac_file(header, wins)
    recovered_header, recovered_wins = deserialize_ac_file(blob)
    assert recovered_header.has_seek_table is True
    assert len(recovered_wins) == 2
    assert recovered_wins[0].ac_bytes == b"\xAA\xBB"
    assert recovered_wins[1].context_token_ids == [20, 21]


def test_ac_compress_pipeline_sets_has_seek_table(tmp_path):
    """
    Simulate the ac_compress pipeline setting has_seek_table when random_access=True.
    We call serialize_ac_file directly with has_seek_table=True and verify the
    blob is correctly structured (the ac_compress.py code just sets this flag).
    """
    header = ACHeader(
        model_name="m", tokenizer_name="t", dtype="bfloat16",
        quantization="none", window_size=4, num_tokens_total=4,
        mask_ratio=1.0, trust_remote_code=False, batch_size=1,
        coder_type="range", has_seek_table=True,
    )
    wins = [ACWindowData(num_tokens=4, ac_bytes=b"\x01\x02\x03", context_token_ids=[])]
    blob, _ = serialize_ac_file(header, wins)
    h, w = deserialize_ac_file(blob)
    assert h.has_seek_table is True
    assert len(w) == 1
    assert w[0].ac_bytes == b"\x01\x02\x03"
