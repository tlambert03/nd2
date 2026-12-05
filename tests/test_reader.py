import gzip
import io
import json
import pickle
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import dask.array as da
import numpy as np
import pytest
from nd2 import ND2File, imread
from nd2._parse._chunk_decode import get_version
from nd2._parse._clx_lite import clx_lite_lookup
from nd2._readers import protocol
from nd2._util import AXIS, is_supported_file
from resource_backed_dask_array import ResourceBackedDaskArray

DATA = Path(__file__).parent / "data"


def test_read_safety(new_nd2: Path):
    with ND2File(new_nd2) as nd:
        for i in range(nd._frame_count):
            nd._rdr.read_frame(i)


def test_position(new_nd2: Path):
    """use position to extract a single stage position with asarray."""
    pytest.importorskip("xarray")
    if new_nd2.stat().st_size > 250_000_000:
        pytest.skip("skipping read on big files")
    with ND2File(new_nd2) as nd:
        dx = nd.to_xarray(delayed=True, position=0, squeeze=False)
        nx = nd.to_xarray(delayed=False, position=0, squeeze=False)
        assert dx.sizes[AXIS.POSITION] == 1
        assert nx.sizes[AXIS.POSITION] == 1
        dx = nd.to_xarray(delayed=True, position=0, squeeze=True)
        nx = nd.to_xarray(delayed=False, position=0, squeeze=True)
        assert AXIS.POSITION not in dx.sizes
        assert AXIS.POSITION not in nx.sizes


def test_dask(new_nd2):
    with ND2File(new_nd2) as nd:
        dsk = nd.to_dask()
        assert isinstance(dsk, da.Array)
        assert dsk.shape == nd.shape
        arr: np.ndarray = np.asarray(dsk[(0,) * (len(nd.shape) - 2)])
        assert isinstance(arr, np.ndarray)
        assert arr.shape == nd.shape[-2:]


def test_dask_closed(single_nd2):
    with ND2File(single_nd2) as nd:
        dsk = nd.to_dask()
    assert isinstance(dsk.compute(), np.ndarray)


def test_full_read(new_nd2):
    pytest.importorskip("xarray")
    with ND2File(new_nd2) as nd:
        if new_nd2.stat().st_size > 500_000_000:
            pytest.skip("skipping full read on big files")
        delayed_xarray: np.ndarray = np.asarray(nd.to_xarray(delayed=True))
        assert delayed_xarray.shape == nd.shape
        np.testing.assert_allclose(delayed_xarray, nd.asarray())


@pytest.mark.skipif(
    np.__version__[0] >= "2", reason="imagecodecs not working for numpy>=2"
)
def test_dask_legacy(old_nd2):
    pytest.importorskip("imagecodecs")
    with ND2File(old_nd2) as nd:
        dsk = nd.to_dask()
        assert isinstance(dsk, da.Array)
        assert dsk.shape == nd.shape
        arr: np.ndarray = np.asarray(dsk[(0,) * (len(nd.shape) - 2)])
        assert isinstance(arr, np.ndarray)
        assert arr.shape == nd.shape[-2:]


def test_full_read_legacy(old_nd2):
    with ND2File(old_nd2) as nd:
        if (old_nd2.stat().st_size > 500_000) and "--runslow" not in sys.argv:
            pytest.skip("use --runslow to test full read")
        delayed_xarray: np.ndarray = np.asarray(nd.to_xarray(delayed=True))
        assert delayed_xarray.shape == nd.shape
        np.testing.assert_allclose(delayed_xarray, nd.asarray())


def test_xarray(new_nd2) -> None:
    xr = pytest.importorskip("xarray")
    with ND2File(new_nd2) as nd:
        xarr = nd.to_xarray()
        assert isinstance(xarr, xr.DataArray)
        assert isinstance(xarr.data, da.Array)
        assert isinstance(nd.to_xarray(squeeze=False), xr.DataArray)

        if new_nd2.name == "dims_t3y32x32.nd2":
            np.testing.assert_allclose(
                xarr.coords["T"], [4.552807, 113.482738, 220.512768]
            )


@pytest.mark.parametrize(
    ("fname", "expected"),
    [
        ("cluster.nd2", [445.1, 11086.2, 21740.2]),  # stored average period is 0
        ("jonas_control002.nd2", [199.4, 10183.9, 20181.8]),  # stored avg < its min
        ("stim1001.nd2", [28.0, 502.7, 4492.6, 4542.6]),  # NETimeLoop phases
        ("aryeh_por003.nd2", [8586.2, 1220822.0, 2418932.3]),  # legacy
    ],
)
def test_time_coords_are_recorded_times(fname: str, expected: list[float]) -> None:
    with ND2File(DATA / fname) as f:
        t = f._time_coords()
        assert len(t) == f.sizes["T"]
        np.testing.assert_allclose(t[: len(expected)], expected, atol=0.1)


@pytest.mark.parametrize(
    ("fname", "times", "expected"),
    [
        ("aryeh_por003.nd2", [], [0, 1200000, 2400000]),  # planned period
        ("jonas_control002.nd2", [], [0, 1944.4, 3888.8]),  # no delay: stored average
        # NETimeLoop with planned periods of 1 and 2 ms: stored average is longer
        ("dims_p2z5t3-2c4y32x32.nd2", [], [0, 18322.5, 36644.9, 54967.4, 73308.3]),
        ("cluster.nd2", [], [0, 1, 2]),  # no period at all: T index
        ("cluster.nd2", [0.0] * 3, [0, 1, 2]),  # recorded times not increasing
    ],
)
def test_time_coords_fallback(fname: str, times: list, expected: list) -> None:
    with ND2File(DATA / fname) as f:
        f._rdr._frame_times_at = lambda frames: times  # type: ignore [method-assign]
        t = f._time_coords()
        assert len(t) == f.sizes["T"]
        np.testing.assert_allclose(t[: len(expected)], expected, atol=0.1)


def test_xarray_legacy(old_nd2):
    xr = pytest.importorskip("xarray")
    with ND2File(old_nd2) as nd:
        xarr = nd.to_xarray()
        assert isinstance(xarr, xr.DataArray)
        assert isinstance(xarr.data, da.Array)
        assert isinstance(nd.to_xarray(squeeze=False), xr.DataArray)


def test_missing():
    with pytest.raises(FileNotFoundError):
        ND2File("asdfs")


def test_imread():
    d = imread(str(DATA / "jonas_header_test2.nd2"))
    assert isinstance(d, np.ndarray)
    assert d.shape == (4, 5, 520, 696)


@pytest.fixture()
def bfshapes():
    with open(DATA / "bf_shapes.json") as f:
        return json.load(f)


def test_bioformats_parity(new_nd2: Path, bfshapes: dict):
    """Testing that match bioformats shapes (or better when bioformats misses it)."""
    if new_nd2.name.startswith("JOBS_") or new_nd2.name in {
        "dims_rgb_t3p2c2z3x64y64.nd2",  # bioformats seems to miss the RGB
        "dims_rgb_c2x64y64.nd2",  # bioformats seems to miss the RGB
        "dims_t3y32x32.nd2",  # bioformats misses T
        "jonas_3.nd2",  # bioformats misses Z
        "cluster.nd2",  # bioformats misses both Z and T
    }:
        return  # bioformats misses XY position info in JOBS files
    try:
        bf_info = {k: v for k, v in bfshapes[new_nd2.name]["shape"].items() if v > 1}
    except KeyError:
        pytest.skip(f"{new_nd2.name} not in stats")
    with ND2File(new_nd2) as nd:
        # doing these weird checks/asserts for better error messages
        if len(bf_info) != len(nd.sizes):
            assert bf_info == nd.sizes
        # allowing for off-by-one errors for now
        if bf_info != nd.sizes and any(
            a < b - 1 or a > b + 1 for a, b in _common_entries(bf_info, nd.sizes)
        ):
            assert bf_info == nd.sizes


def _common_entries(*dcts):
    if not dcts:
        return
    for i in set(dcts[0]).intersection(*dcts[1:]):
        yield tuple(d[i] for d in dcts)


def test_pickle_open_reader(single_nd2):
    """test that we can pickle and restore an ND2File"""
    f = ND2File(single_nd2)
    pf = pickle.dumps(f)
    assert isinstance(pf, bytes)
    f2: ND2File = pickle.loads(pf)
    np.testing.assert_array_equal(f, f2)
    f.close()
    f2.close()


def test_pickle_closed_reader(single_nd2):
    """test that we can pickle and restore an ND2File"""
    f = ND2File(single_nd2)
    f.close()
    pf = pickle.dumps(f)
    assert isinstance(pf, bytes)
    f2: ND2File = pickle.loads(pf)
    assert f.closed
    assert f2.closed


def test_pickle_dask_wrapper(single_nd2):
    """test that we can pickle and restore just the dask wrapper"""

    # test that we can pickle and restore a file
    with ND2File(single_nd2) as f:
        d = f.to_dask()

    pd = pickle.dumps(d)
    assert isinstance(pd, bytes)
    d2 = pickle.loads(pd)
    assert isinstance(d2, ResourceBackedDaskArray)
    np.testing.assert_array_equal(d, d2)


# in v1.7.0.0, the sdk missed z coords for these
OLD_SDK_MISSES_COORDS = (
    (
        "jonas_100217_OD122_001.nd2",
        {"T": 25, "Z": 29, "C": 2, "Y": 311, "X": 277},
    ),
    (
        "jonas_512c_nikonTest_two.nd2",
        {"T": 16, "Z": 11, "C": 2, "Y": 520, "X": 696},
    ),
)


@pytest.mark.parametrize(("fname", "sizes"), OLD_SDK_MISSES_COORDS)
def test_sizes(fname, sizes):
    with ND2File(DATA / fname) as f:
        assert f.sizes == sizes


@pytest.mark.parametrize("validate", [True, False])
def test_chunkmap(validate):
    d = imread(str(DATA / "1.2audrosophila.nd2"), validate_frames=validate)
    expected: np.ndarray = np.array(
        [
            [57, 11, 51, 60, 92],
            [9, 19, 63, 80, 90],
            [17, 4, 47, 104, 62],
            [33, 28, 48, 36, 53],
            [67, 73, 86, 64, 69],
        ],
        dtype="uint16",
    )

    assert isinstance(d, np.ndarray)
    assert d.shape == (512, 512)
    assert np.array_equal(d[250:255, 250:255], expected)


def test_compressed():
    data = imread(DATA / "compressed_lossless.nd2")
    expected = np.asarray(
        [
            [
                [151, 131, 130, 120],
                [124, 125, 131, 126],
                [123, 121, 121, 138],
                [119, 123, 141, 114],
            ],
            [
                [133, 121, 128, 128],
                [136, 130, 141, 137],
                [115, 125, 115, 101],
                [132, 141, 131, 120],
            ],
        ]
    ).astype("uint16")
    assert np.array_equal(data[:, 100:104, 100:104], expected)


def test_extra_width_bytes():
    expected = [
        [203, 195, 193, 197],
        [203, 195, 195, 197],
        [205, 191, 192, 190],
        [204, 201, 196, 206],
    ]

    im = imread(str(DATA / "jonas_JJ1473_control_24h_JJ1473_control_24h_03.nd2"))
    np.testing.assert_array_equal(im[0, 0, :4, :4], expected)


def test_gc_triggers_cleanup(single_nd2):
    # this test takes advantage of the `no_files_left_open``
    # fixture in conftest to ensure that the file is closed
    import gc

    f: ND2File | None = ND2File(single_nd2)

    with pytest.warns(UserWarning, match="ND2File file not closed"):
        f = None  # noqa: F841
        gc.collect()


def test_file_handles(single_nd2: Path) -> None:
    """Test that we can open a file with a file handle also"""
    # just for coverage, since usually it will use the filehandle
    assert get_version(single_nd2) == (3, 0)

    with open(single_nd2, "rb") as fh:
        assert is_supported_file(fh)
        f = ND2File(fh)
        assert f.path == str(single_nd2)
        assert f.version == (3, 0)
        assert isinstance(f.asarray(), np.ndarray)
    assert fh.closed
    assert f.closed


def test_url_handle_closed_on_reader_create_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Handle(io.BytesIO):
        pass

    handle = Handle(b"NOT!")
    monkeypatch.setattr(protocol, "open_fsspec_url", lambda *args, **kwargs: handle)

    with pytest.raises(OSError, match="not recognized as ND2"):
        protocol.ND2Reader.create("s3://bucket/not-nd2")

    assert handle.closed


def test_threaded_read_frame_without_mmap(single_nd2: Path) -> None:
    # file-likes without fileno() fall back to seek+read, which must be locked
    with ND2File(single_nd2) as f:
        expected = [f.read_frame(i).copy() for i in range(f._frame_count)]

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        with ND2File(io.BytesIO(single_nd2.read_bytes())) as f:
            idxs = list(range(len(expected))) * 1000
            with ThreadPoolExecutor(8) as ex:
                for i, frame in zip(idxs, ex.map(f.read_frame, idxs), strict=False):
                    np.testing.assert_array_equal(frame, expected[i])
    finally:
        sys.setswitchinterval(interval)


def test_file_handle_reopen(single_nd2: Path) -> None:
    # named local file handles may be reopened by name after closing
    with open(single_nd2, "rb") as fh, ND2File(fh) as f:
        assert f.path == str(single_nd2)
        assert single_nd2.name in repr(f) and str(single_nd2.parent) not in repr(f)
        delayed = f.to_dask()
    assert f.closed
    np.testing.assert_array_equal(delayed.compute(), imread(single_nd2))


def test_unnamed_file_like_cannot_reopen(single_nd2: Path) -> None:
    f = ND2File(io.BytesIO(single_nd2.read_bytes()))
    assert f.path == ""
    f.close()
    with pytest.raises(RuntimeError, match="Cannot reopen an unnamed file-like"):
        f.open()


def test_is_supported_file_custom_opener(single_nd2: Path) -> None:
    opened: list = []

    def _open(path):
        opened.append(path)
        return open(path, "rb")

    assert is_supported_file(single_nd2, open_=_open)
    assert opened == [single_nd2]


def test_wrapped_file_handle_not_mmapped(single_nd2: Path, tmp_path: Path) -> None:
    # GzipFile.fileno() proxies the *compressed* file, so mmap must not be used
    gz = tmp_path / "file.nd2.gz"
    with gzip.open(gz, "wb") as out:
        out.write(single_nd2.read_bytes())
    with gzip.open(gz, "rb") as fh, ND2File(fh) as f:
        assert f._rdr._mmap is None
        np.testing.assert_array_equal(f.asarray(), imread(single_nd2))


def test_truncated_file_without_mmap(single_nd2: Path) -> None:
    # a chunkmap pointing past EOF gives a blank frame, as with the mmap path
    with ND2File(io.BytesIO(single_nd2.read_bytes())) as f:
        assert f._rdr._mmap is None
        last = f._frame_count - 1
        f._rdr._frame_offsets[last] = single_nd2.stat().st_size + 1
        assert not f.read_frame(last).any()


def test_missing_frame_padded_rows() -> None:
    # rows are padded on disk (248 px stride for a 247 px wide image)
    with ND2File(DATA / "jonas_control002.nd2") as f:
        expected_shape = f.read_frame(0).shape
        del f._rdr._frame_offsets[1]
        frame = f.read_frame(1)
    assert frame.shape == expected_shape
    assert not frame.any()


@pytest.mark.parametrize(
    ("fname", "labels"),
    [
        ("dims_rgb.nd2", ["Blue", "Green", "Red"]),  # modern files store BGR
        ("aryeh_Time_sequence_24.nd2", ["Red", "Green", "Blue"]),  # legacy
    ],
)
def test_rgb_coords(fname: str, labels: list[str]) -> None:
    pytest.importorskip("xarray")
    with ND2File(DATA / fname) as f:
        assert list(f.to_xarray(delayed=True).coords[AXIS.RGB]) == labels


def test_unpadded_frame_chunk_names() -> None:
    # frame data in this file doesn't start at chunk + 4096 (chunk names are
    # unpadded), so it must be located from the chunk header
    with ND2File(DATA / "jonas_jonas_nd2Test_Exception9_e3.nd2") as f:
        np.testing.assert_array_equal(f.read_frame(0)[0, :5], [98, 91, 106, 106, 88])


def test_validate_frames_finds_misplaced_frame(single_nd2: Path) -> None:
    with ND2File(single_nd2) as f:
        expected = f.read_frame(1).copy()
    with ND2File(single_nd2, validate_frames=True) as f:
        offset, size = f._rdr.chunkmap[b"ImageDataSeq|1!"]
        f._rdr.chunkmap[b"ImageDataSeq|1!"] = (offset + 512, size)  # wrong entry
        np.testing.assert_array_equal(f.read_frame(1), expected)


def test_validate_frames_missing_frame(single_nd2: Path) -> None:
    with ND2File(single_nd2, validate_frames=True, search_window=1) as f:
        offset, size = f._rdr.chunkmap[b"ImageDataSeq|1!"]
        f._rdr.chunkmap[b"ImageDataSeq|1!"] = (offset + 5000, size)  # out of window
        with pytest.warns(UserWarning, match="Could not find data for 1 frame"):
            assert not f.read_frame(1).any()


@pytest.mark.parametrize("index", [3, -1])
def test_read_frame_out_of_range(index: int) -> None:
    with ND2File(DATA / "dims_t3c2y32x32.nd2") as f:  # 3 frames
        with pytest.raises(IndexError):
            f.read_frame(index)


def test_lossy_compression_not_supported() -> None:
    with ND2File(DATA / "compressed_lossless.nd2") as f:
        attrs = f._rdr.attributes()
        f._rdr._attributes = attrs._replace(compressionType="lossy")  # type: ignore
        with pytest.raises(NotImplementedError):
            f.read_frame(0)


def test_legacy_header_check(tmp_path: Path) -> None:
    # right box length, wrong box type
    path = tmp_path / "bad.nd2"
    path.write_bytes(b"\x00\x00\x00\x0cXXXX" + bytes(64))
    with pytest.raises(ValueError, match="Legacy ND2"):
        ND2File(path)


def test_legacy_metadata() -> None:
    with ND2File(DATA / "aryeh_multipoint.nd2") as f:
        # stored as SignificantBits: 14; pixels saturate at 16383
        assert f.attributes.bitsPerComponentSignificant == 14
        # 5 plane z stack with 0.5 µm step
        volume = f.metadata.channels[0].volume  # type: ignore
        assert volume.axesCalibration[2] == 0.5
        assert volume.axesCalibrated[2]
        # stored as "false", used to parse as True
        assert f.frame_metadata(0)["CameraSetting"]["FlippedUpDown"] is False  # type: ignore


@pytest.mark.parametrize(
    "fname", ["dims_p2z5t3-2c4y32x32.nd2", "dims_rgb_c2x64y64.nd2"]
)
def test_first_frame_without_decoding_metadata(fname: str) -> None:
    # the metadata chunk can be large; attributes only needs the channel count
    with ND2File(DATA / fname) as f:
        f.read_frame(0)
        assert f._rdr._raw_image_metadata is None  # type: ignore [attr-defined]
        assert f.attributes.channelCount == len(f.metadata.channels or [])

        data = f._rdr._load_chunk(b"ImageMetadataSeqLV|0!")  # type: ignore
        with pytest.raises(KeyError):
            clx_lite_lookup(data, "SLxPictureMetadata", "sPicturePlanes", "nope")
