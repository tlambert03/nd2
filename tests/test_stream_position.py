import io

import pytest

from nd2._util import NEW_HEADER_MAGIC, is_supported_file


def test_detection_preserves_stream_position() -> None:
    for header in (NEW_HEADER_MAGIC, b"nope"):
        stream = io.BytesIO(header + b"payload")
        stream.seek(2)
        assert is_supported_file(stream) == (header == NEW_HEADER_MAGIC)
        assert stream.tell() == 2


def test_position_restored_on_read_error() -> None:
    class Unreadable(io.BytesIO):
        def read(self, size: int | None = -1, /) -> bytes:
            raise OSError("read failed")

    stream = Unreadable(b"data")
    stream.seek(2)
    with pytest.raises(OSError, match="read failed"):
        is_supported_file(stream)
    assert stream.tell() == 2
