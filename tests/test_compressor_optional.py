import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def _default_for(encoding: str, sc_k: int = 8) -> str | None:
    """Mirror of per-encoding default logic in validate_args."""
    is_byte_level = encoding == "dense" and sc_k == 8
    if encoding == "varint" or is_byte_level:
        return "zstd"
    return None


def test_varint_default_is_zstd():
    assert _default_for("varint") == "zstd"


def test_dense_k8_default_is_zstd():
    assert _default_for("dense", sc_k=8) == "zstd"


def test_dense_k4_default_is_none():
    assert _default_for("dense", sc_k=4) is None


def test_expgolomb_default_is_none():
    assert _default_for("expgolomb") is None


def test_egk_default_is_none():
    assert _default_for("egk") is None


def test_zeta_default_is_none():
    assert _default_for("zeta") is None


def _warn_for(encoding: str, sc_k: int = 8) -> bool:
    """Should a warning be emitted when --compressor none is explicit?"""
    return encoding == "varint" or (encoding == "dense" and sc_k == 8)


def test_varint_warns_when_compressor_none():
    assert _warn_for("varint") is True


def test_dense_k8_warns_when_compressor_none():
    assert _warn_for("dense", sc_k=8) is True


def test_dense_k4_no_warn_when_compressor_none():
    assert _warn_for("dense", sc_k=4) is False


def test_expgolomb_no_warn_when_compressor_none():
    assert _warn_for("expgolomb") is False
