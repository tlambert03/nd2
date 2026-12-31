from __future__ import annotations

import io
import re
import struct
import zlib
from contextlib import suppress
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Final, TypeAlias

    JsonValueType: TypeAlias = (
        dict[str, "JsonValueType"] | int | str | float | bool | list | None
    )


strctBB = struct.Struct("BB")  # 2x uint8_t
strctIQ = struct.Struct("<IQ")  # 1x uint32_t, 1x uint64_t
strctB = struct.Struct("B")  # uint8_t
strctI = struct.Struct("I")  # uint32_t
strcti = struct.Struct("i")  # int32_t
strctq = struct.Struct("q")  # int64_t
strctQ = struct.Struct("Q")  # uint64_t
strctd = struct.Struct("d")  # float64_t
strctf = struct.Struct("f")  # float32_t
lower = re.compile("^[_a-z]*")


def _unpack_bool(stream: io.BytesIO) -> bool:
    data = stream.read(strctB.size)
    return bool(strctB.unpack(data)[0])
    # strangely enough, sometimes this value is something other than 0 or 1
    # `dims_p1z5t3c2y32x32.nd2` for example has a value of 116
    # this results in a case where readlimfile dumps a boolean of False
    # but LIMFILE_EXPORT json experiment (in JsonBridge.cpp) dumps a boolean of True
    # return strctB.unpack(data)[0] == 1


def _unpack_int32(stream: io.BytesIO) -> int:
    return int(strcti.unpack(stream.read(strcti.size))[0])


def _unpack_uint32(stream: io.BytesIO) -> int:
    return int(strctI.unpack(stream.read(strctI.size))[0])


def _unpack_int64(stream: io.BytesIO) -> int:
    return int(strctq.unpack(stream.read(strctq.size))[0])


def _unpack_uint64(stream: io.BytesIO) -> int:
    return int(strctQ.unpack(stream.read(strctQ.size))[0])


def _unpack_double(stream: io.BytesIO) -> float:
    return float(strctd.unpack(stream.read(strctd.size))[0])


def _unpack_void_pointer(stream: io.BytesIO) -> int:
    # TODO: i think nd2 will actually return a encodeBase64 string
    return strctQ.unpack(stream.read(strctQ.size))[0]  # type: ignore


def _unpack_string(data: io.BytesIO) -> str:
    value = data.read(2)
    # the string ends at the first instance of \x00\x00
    while not value.endswith(b"\x00\x00"):
        next_data = data.read(2)
        if len(next_data) == 0:
            break
        value += next_data

    try:
        return value.decode("utf16")[:-1]
    except UnicodeDecodeError:
        return value.decode("utf8")


class ELxLiteVariantType:
    UNKNOWN: Final = 0
    BOOL: Final = 1
    INT32: Final = 2
    UINT32: Final = 3
    INT64: Final = 4
    UINT64: Final = 5
    DOUBLE: Final = 6
    VOIDPOINTER: Final = 7
    STRING: Final = 8
    BYTEARRAY: Final = 9
    DEPRECATED: Final = 10
    LEVEL: Final = 11
    COMPRESS: Final = 76  # 'L'


_PARSERS: dict[int, Callable[[io.BytesIO], Any]] = {
    ELxLiteVariantType.BOOL: _unpack_bool,  # 1
    ELxLiteVariantType.INT32: _unpack_int32,  # 2
    ELxLiteVariantType.UINT32: _unpack_uint32,  # 3
    ELxLiteVariantType.INT64: _unpack_int64,  # 4
    ELxLiteVariantType.UINT64: _unpack_uint64,  # 5
    ELxLiteVariantType.DOUBLE: _unpack_double,  # 6
    ELxLiteVariantType.VOIDPOINTER: _unpack_void_pointer,  # 7
    ELxLiteVariantType.STRING: _unpack_string,  # 8
    # BYTEARRAY (9) is handled inline in json_from_clx_lite_variant because
    # some chunks (e.g. JOBS definitions) embed CLX Lite structures inside
    # BYTEARRAY fields that need recursive decoding.
}


def _starts_with_clx_header(data: bytes) -> bool:
    """Quick check whether data begins with a plausible CLX Lite record header.

    This is used as a guard before attempting recursive decoding of BYTEARRAY
    payloads.  False positives are acceptable (the actual parse is wrapped in
    ``suppress(Exception)``); false negatives just mean we skip the attempt
    and return the raw bytes.

    CLX Lite records start with ``[type_byte, name_length, ...name_utf16...]``.
    We require *name_length >= 2* so that plain boolean-flag arrays like
    ``pItemValid = [1, 1, 0, 0, ...]`` are never mistaken for CLX data
    (byte 1 would be name_length=1, which is just the null-terminator).
    See: https://github.com/tlambert03/nd2/issues/288
    """
    if len(data) < 4:
        return False
    data_type, name_length = data[0], data[1]
    if data_type == 76:  # COMPRESS
        return True
    return (1 <= data_type <= 11) and name_length >= 2


def _chunk_name_and_dtype(
    stream: io.BytesIO, strip_prefix: bool = True
) -> tuple[str, int]:
    header = stream.read(strctBB.size)
    if not header:
        return ("", -1)

    data_type, name_length = strctBB.unpack(header)
    if data_type in (ELxLiteVariantType.DEPRECATED, ELxLiteVariantType.UNKNOWN):
        raise ValueError(  # pragma: no cover
            f"Unknown data type in metadata header: {data_type}"
        )
    elif data_type == ELxLiteVariantType.COMPRESS:
        name = ""
    else:
        # name of the section is a utf16 string of length `name_length * 2`
        name = stream.read(name_length * 2).decode("utf16")[:-1]
        if strip_prefix:
            name = lower.sub("", name)
    return (name, data_type)


def clx_lite_lookup(data: bytes, *path: str) -> JsonValueType:
    """Return the value at `path` (unstripped names), skipping everything else.

    Much faster than decoding the whole structure when it is large.
    Raises KeyError if the path is not found.
    """
    if data[:1] == b"L":  # compressed
        data = zlib.decompress(data[12:])
    stream = io.BytesIO(data)
    count = 1  # number of items at the current level
    for depth, key in enumerate(path):
        last = depth == len(path) - 1
        for _ in range(count):
            start = stream.tell()
            name, data_type = _chunk_name_and_dtype(stream, strip_prefix=False)
            if data_type == ELxLiteVariantType.LEVEL:
                item_count, length = strctIQ.unpack(stream.read(strctIQ.size))
                if name == key and not last:
                    count = item_count
                    break
                stream.seek(start + length + item_count * 8)
            elif data_type == ELxLiteVariantType.BYTEARRAY:
                stream.seek(_unpack_uint64(stream), 1)
            elif data_type in _PARSERS:
                value = _PARSERS[data_type](stream)
                if name == key and last:
                    return cast("JsonValueType", value)
            else:
                raise KeyError(key)
        else:
            raise KeyError(key)
    raise KeyError(path[-1])


# lite variant
def clx_lite_items(data: bytes | io.BytesIO, _count: int = 1) -> list[tuple[str, Any]]:
    """Decode to ordered `(name, value)` pairs, keeping repeated names.

    Levels decode to lists of pairs too. Names keep their type prefix.
    """
    items: list[tuple[str, Any]] = []
    stream = data if isinstance(data, io.BytesIO) else io.BytesIO(data)
    for _ in range(_count):
        curs = stream.tell()
        name, data_type = _chunk_name_and_dtype(stream, strip_prefix=False)
        if data_type == -1:
            break
        if data_type == ELxLiteVariantType.COMPRESS:
            stream.seek(10, 1)
            return clx_lite_items(zlib.decompress(stream.read()))
        value: Any
        if data_type == ELxLiteVariantType.LEVEL:
            count, length = strctIQ.unpack(stream.read(strctIQ.size))
            value = clx_lite_items(stream.read(length - (stream.tell() - curs)), count)
            stream.seek(count * 8, 1)
        elif data_type == ELxLiteVariantType.BYTEARRAY:
            value = list(stream.read(_unpack_uint64(stream)))
        else:
            value = _PARSERS[data_type](stream) if data_type in _PARSERS else None
        items.append((name, value))
    return items


def json_from_clx_lite_variant(
    data: bytes | io.BytesIO,
    strip_prefix: bool = True,
    _count: int = 1,
    *,
    lists_to_indexed_dicts: bool = True,
) -> dict[str, JsonValueType]:
    output: dict[str, JsonValueType] = {}
    if not data:
        return output

    stream = data if isinstance(data, io.BytesIO) else io.BytesIO(data)

    for _ in range(_count):
        curs = stream.tell()

        name, data_type = _chunk_name_and_dtype(stream, strip_prefix)

        if data_type == ELxLiteVariantType.COMPRESS:
            stream.seek(10, 1)
            deflated = zlib.decompress(stream.read())
            return json_from_clx_lite_variant(
                deflated,
                strip_prefix,
                lists_to_indexed_dicts=lists_to_indexed_dicts,
            )

        if data_type == -1:
            # never seen this, but it's in the sdk
            break  # pragma: no cover

        value: JsonValueType
        if data_type == ELxLiteVariantType.LEVEL:
            item_count, length = strctIQ.unpack(stream.read(strctIQ.size))
            next_data_length = stream.read(length - (stream.tell() - curs))
            val: dict = json_from_clx_lite_variant(
                next_data_length,
                strip_prefix,
                item_count,
                lists_to_indexed_dicts=lists_to_indexed_dicts,
            )
            stream.seek(item_count * 8, 1)
            # In the binary format, list items have empty ("") names.
            # LIM's JSON export converts these to indexed keys: i0000000000, etc.
            if len(val) == 1 and "" in val:
                value = val[""]
                if not isinstance(value, list):
                    value = [value]
                if lists_to_indexed_dicts:
                    value = {f"i{n:010}": x for n, x in enumerate(value)}
            else:
                value = val

        elif data_type == ELxLiteVariantType.BYTEARRAY:
            size = _unpack_uint64(stream)
            raw_bytes = stream.read(size)
            # Try to recursively decode as nested CLX Lite (used by JOBS
            # task Data/SlotConnections/etc. fields). If the bytes don't
            # start with a valid CLX Lite header, or decoding fails,
            # fall back to a plain list[int] (used by pItemValid, camera
            # matrices, etc.).  The key constraint is that the fallback
            # must always be list[int], never a string — downstream
            # consumers iterate over the values directly.
            # See: https://github.com/tlambert03/nd2/issues/293
            value = None
            if _starts_with_clx_header(raw_bytes):
                with suppress(Exception):
                    value = json_from_clx_lite_variant(
                        raw_bytes,
                        strip_prefix,
                        lists_to_indexed_dicts=lists_to_indexed_dicts,
                    )
            if not value:
                value = list(raw_bytes)

        elif data_type in _PARSERS:
            value = _PARSERS[data_type](stream)
        else:
            # also never seen this
            value = None  # pragma: no cover
        if name == "" and name in output:
            # nd2 uses empty strings as keys for lists
            if not isinstance(output[name], list):
                output[name] = [output[name]]
            cast("list", output[name]).append(value)
        else:
            output[name] = value

    return output
