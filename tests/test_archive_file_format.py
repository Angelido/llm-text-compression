import pytest
from formats.archive_file_format import (
    LLMA_MAGIC,
    FileIndexEntry,
    serialize_archive,
    deserialize_archive_index,
)

DUMMY_HEADER = b'{"model": "test"}'
DUMMY_LORA = b"\x01\x02\x03"
ENTRIES = [
    FileIndexEntry("src/a.py", original_bytes=100, original_chars=98,
                   num_tokens=25, num_windows=1, payload_offset=0),
    FileIndexEntry("src/b.py", original_bytes=200, original_chars=195,
                   num_tokens=50, num_windows=2, payload_offset=0),
]
PAYLOADS = [b"\xaa\xbb", b"\xcc\xdd\xee"]

def test_magic_prefix():
    blob = serialize_archive(DUMMY_HEADER, None, ENTRIES, PAYLOADS)
    assert blob[:8] == LLMA_MAGIC

def test_roundtrip_no_lora():
    blob = serialize_archive(DUMMY_HEADER, None, ENTRIES, PAYLOADS)
    hdr, lora, entries, first_off = deserialize_archive_index(blob)
    assert hdr == DUMMY_HEADER
    assert lora is None
    assert len(entries) == 2
    assert entries[0].path == "src/a.py"
    assert entries[0].original_bytes == 100
    assert entries[1].num_windows == 2
    # payload_offset fields must be absolute byte positions
    import struct
    p0 = entries[0].payload_offset
    p1 = entries[1].payload_offset
    assert blob[p0 : p0 + len(PAYLOADS[0])] == PAYLOADS[0]
    assert blob[p1 : p1 + len(PAYLOADS[1])] == PAYLOADS[1]

def test_roundtrip_with_lora():
    blob = serialize_archive(DUMMY_HEADER, DUMMY_LORA, ENTRIES, PAYLOADS)
    _, lora, entries, _ = deserialize_archive_index(blob)
    assert lora == DUMMY_LORA
    assert len(entries) == 2

def test_crc32_mismatch():
    blob = bytearray(serialize_archive(DUMMY_HEADER, None, ENTRIES, PAYLOADS))
    blob[-1] ^= 0xFF  # corrupt last byte of CRC
    with pytest.raises(ValueError, match="CRC"):
        deserialize_archive_index(bytes(blob))
