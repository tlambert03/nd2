import io

from nd2._util import NEW_HEADER_MAGIC, is_supported_file


def test_detection_preserves_stream_position() -> None:
    for header in (NEW_HEADER_MAGIC, b"nope"):
        stream = io.BytesIO(header + b"payload")
        stream.seek(2)
        assert is_supported_file(stream) == (header == NEW_HEADER_MAGIC)
        assert stream.tell() == 2
