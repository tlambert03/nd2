from __future__ import annotations

import datetime
import json
import sys
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import dask.array as da
import numpy as np
import pytest
from nd2 import ND2File, _util, structures
from nd2._parse._chunk_decode import ND2_FILE_SIGNATURE
from nd2._parse._parse import load_custom_description
from nd2._sdk_types import ELxModalityMask

sys.path.append(str(Path(__file__).parent.parent / "scripts"))
from nd2_describe import get_nd2_stats

try:
    import xarray as xr
except ImportError:
    xr = None


with open("tests/samples_metadata.json") as f:
    EXPECTED = json.load(f)

DATA = Path(__file__).parent / "data"
EXPECTED = {k: v for k, v in EXPECTED.items() if not _util.is_legacy(DATA / k)}


@pytest.mark.parametrize("path", EXPECTED, ids=lambda x: f"{x}_{EXPECTED[x]['ver']}")
def test_metadata_integrity(path: str) -> None:
    """Test that the current API matches the expected output for sample data."""
    name, stats = get_nd2_stats(DATA / path)

    # normalize serizalized stuff
    stats = json.loads(json.dumps(stats, default=str))

    for key in stats:
        # The SDK has a bug in position name fetching... we do it better, so just clear
        if key == "experiment" and stats["ver"] >= "Ver3.0":
            _clear_names(stats[key], EXPECTED[name][key])
        assert stats[key] == EXPECTED[name][key], f"{key} mismatch"


def _clear_names(*exps: Any) -> None:
    for exp in exps:
        for item in exp:
            if item["type"] == "XYPosLoop":
                for point in item["parameters"]["points"]:
                    point.pop("name", None)


def test_decode_all_chunks(new_nd2: Path) -> None:
    with ND2File(new_nd2) as f:
        for key in f._rdr.chunkmap:
            if not key.startswith((b"ImageDataSeq", b"CustomData", ND2_FILE_SIGNATURE)):
                f._rdr._decode_chunk(key)


def test_metadata_extraction(new_nd2: Path) -> None:
    assert ND2File.is_supported_file(new_nd2)
    with ND2File(new_nd2) as nd:
        assert repr(nd)
        assert nd.path == str(new_nd2)
        assert not nd.closed

        assert isinstance(nd._rdr._seq_count(), int)
        assert isinstance(nd.attributes, structures.Attributes)

        # TODO: deal with typing when metadata is completely missing
        assert isinstance(nd.metadata, structures.Metadata)
        for i in range(nd._rdr._seq_count()):
            assert isinstance(nd.frame_metadata(i), structures.FrameMetadata)
        assert isinstance(nd.experiment, list)
        assert isinstance(nd.loop_indices, tuple)
        assert all(isinstance(x, dict) for x in nd.loop_indices)
        assert isinstance(nd.text_info, dict)
        assert isinstance(nd.sizes, MappingProxyType)
        assert isinstance(nd.custom_data, dict)
        assert isinstance(nd.shape, tuple)
        assert isinstance(nd.size, int)
        assert isinstance(nd.closed, bool)
        assert isinstance(nd.ndim, int)
        _bd = nd.binary_data
        assert all(isinstance(x, structures.ROI) for x in nd.rois.values())
        assert isinstance(nd.is_rgb, bool)
        assert isinstance(nd.nbytes, int)

        assert isinstance(nd.unstructured_metadata(), dict)
        assert isinstance(nd.events(), list)

    assert nd.closed


def test_metadata_extraction_legacy(old_nd2: Path) -> None:
    assert ND2File.is_supported_file(old_nd2)
    with ND2File(old_nd2) as nd:
        assert repr(nd)
        assert nd.path == str(old_nd2)
        assert not nd.closed

        assert isinstance(nd.attributes, structures.Attributes)

        # # TODO: deal with typing when metadata is completely missing
        # assert isinstance(nd.metadata, structures.Metadata)
        assert isinstance(nd.experiment, list)
        assert isinstance(nd.text_info, dict)
        assert isinstance(nd.metadata, structures.Metadata)
        if xr is not None:
            xarr = nd.to_xarray()
            assert isinstance(xarr, xr.DataArray)
            assert isinstance(xarr.data, da.Array)

        with pytest.warns(UserWarning, match="not implemented"):
            nd.events()

    assert nd.closed


def test_events() -> None:
    # this method is smoke-tested for every file above...
    # but specific values are asserted here:
    with ND2File(DATA / "cluster.nd2") as f:
        rd = f.events(orient="list")

        headers = list(rd)
        row_0 = [rd[h][0] for h in headers]
        assert headers == [
            _util.TIME_KEY,
            "Index",
            "T Index",
            "Z Index",
            "Z-Series",
            "Camera 1 Temperature [°C]",
            "Laser Power; 1.channel [%]",
            "High Voltage; 1.channel",
            "Laser Power; 2.channel [%]",
            "High Voltage; 2.channel",
            "Laser Power; 3.channel [%]",
            "High Voltage; 3.channel",
            "Laser Power; 4.channel [%]",
            "High Voltage; 4.channel",
            "Camera 1 Exposure Time [ms]",
            "High Voltage; TD",
            "PFS Offset",
            "PFS Status",
            "X Coord [µm]",
            "Y Coord [µm]",
            "Ti ZDrive [µm]",
        ]
        assert row_0 == [
            0.44508349828422067,
            0,
            0,
            0,
            -2.0,
            -5.0,
            0.0,
            0,
            0.5,
            37,
            10.758400000000002,
            137,
            9.0,
            75,
            8.1,
            0,
            -1,
            7,
            -26056.951209195162,
            -4155.462732842248,
            3916.7250000000004,
        ]


@pytest.mark.parametrize("orient", ["records", "dict", "list"])
def test_events2(new_nd2: Path, orient: Literal["records", "dict", "list"]) -> None:
    with ND2File(new_nd2) as f:
        events = f.events(orient=orient)

    assert isinstance(events, list if orient == "records" else dict)
    if events and isinstance(events, dict):
        assert _util.TIME_KEY in events

    pd = pytest.importorskip("pandas")
    print(pd.DataFrame(events))


def test_compressed_metadata() -> None:
    with ND2File(DATA / "rois.nd2") as f:
        chunk = f._rdr._decode_chunk(b"CustomData|CustomDescriptionV1_0!")
        assert "CLxCustomDescription" in chunk
        assert "Name" in chunk["CLxCustomDescription"]


def test_cached_decoded_chunks() -> None:
    # test fix to https://github.com/tlambert03/nd2/issues/255
    with ND2File("tests/data/dims_p2z5t3-2c4y32x32.nd2") as f:
        _meta = f.unstructured_metadata()
        assert f.sizes

    with ND2File("tests/data/dims_p2z5t3-2c4y32x32.nd2") as f:
        assert f.sizes
        _meta = f.unstructured_metadata()


def test_zstack_frame_position_varies() -> None:
    # test fix to https://github.com/tlambert03/nd2/issues/311
    # z position was constant across a ZStackLoop instead of stepping per-plane
    with ND2File(DATA / "dims_p1z5t3c2y32x32.nd2") as f:
        z = [
            f.frame_metadata(i).channels[0].position.stagePositionUm[2]
            for i in range(5)
        ]
        step = f.experiment[2].parameters.stepUm  # type: ignore[union-attr]

    assert z == pytest.approx([z[0] + n * step for n in range(5)])
    assert len(set(z)) == 5  # z must not be constant across the stack


def _frame_z_vs_recorded(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return (frame_metadata z, z recorded by NIS) for every frame in `path`."""
    if not path.exists():
        pytest.skip(f"{path.name} not present in sample data")
    with ND2File(path) as f:
        events = f.events(orient="list")
        # older files spell it "Z coord"
        col = next((c for c in events if c.lower().startswith("z coord")), None)
        if col is None:
            pytest.skip(f"{path.name} has no recorded z")
        z = [
            f.frame_metadata(i).channels[0].position.stagePositionUm[2]
            for i in range(len(f.loop_indices))
        ]
    return np.asarray(z), np.asarray(events[col], dtype=float)


@pytest.mark.parametrize(
    "name",
    [
        "bottom_to_top.nd2",  # no XY loop, bottom-to-top, home=2
        "top_to_bottom.nd2",  # no XY loop, top-to-bottom, home=2
        "dims_z5t3c2y32x32.nd2",  # no XY loop, bottom-to-top, home=2
        "1_noadd_020.nd2",  # no XY loop, piezo, bottom-to-top, home=5
        "dims_p4z5t3c2y32x32.nd2",  # XY loop with "include Z", home=2
        "rylie_SIM_A6L2m67.nd2",  # NIS 4.60, inverted z drive (no flip)
        "jonas_512c_nikonTest_two.nd2",  # NIS 3.00, inverted z drive (flipped)
    ],
)
def test_zstack_frame_position_matches_recorded(name: str) -> None:
    # https://github.com/tlambert03/nd2/issues/311
    # per-plane z must match the z recorded by NIS-Elements for each frame
    z, recorded = _frame_z_vs_recorded(DATA / name)
    # the recorded z includes some stage noise
    assert z == pytest.approx(recorded, abs=0.05)


@pytest.mark.parametrize(
    ("name", "jdn"),
    [
        ("jonas_3.nd2", None),  # stores -1
        ("jonas_control002.nd2", None),  # stores 397.7
        ("jonas_jonas_nd2Test_Exception9_e3.nd2", None),  # stores 1721424.5 (year 1)
        ("cluster.nd2", float("inf")),
    ],
)
def test_invalid_absolute_time_gives_no_acquisition_date(name: str, jdn: float) -> None:
    with ND2File(DATA / name) as f:
        if jdn is not None:
            f._rdr._cached_global_metadata()["time"]["absoluteJulianDayNumber"] = jdn  # type: ignore [attr-defined]
        assert f._rdr._acquisition_datetime() is None  # type: ignore [attr-defined]
        assert f.ome_metadata().images[0].acquisition_date is None


def _set_sample_objective_mag(f: ND2File, mag: float) -> None:
    raw = f._rdr._cached_raw_metadata()  # type: ignore [attr-defined]
    sample = raw["sPicturePlanes"]["sSampleSetting"]["a0"]
    sample["pObjectiveSetting"]["dObjectiveMag"] = mag


@pytest.mark.parametrize(
    ("name", "patch", "expected"),
    [
        ("dims_c1y32x32.nd2", None, 10.0),
        # per-channel objective setting wins over the optics text
        ("dims_c1y32x32.nd2", lambda f: _set_sample_objective_mag(f, 63.0), 63.0),
        # no optics text: parsed from the objective name ("Plan Apo 60x WI DIC H")
        ("jonas_3.nd2", None, 60.0),
        # an "x" before the magnification used to raise TypeError
        (
            "cluster.nd2",
            lambda f: setattr(f._rdr, "text_info", lambda: {"optics": "Extra LWD 20x"}),
            20.0,
        ),
    ],
)
def test_objective_magnification(name: str, patch: Any, expected: float) -> None:
    with ND2File(DATA / name) as f:
        if patch is not None:
            patch(f)
        for channel in f.metadata.channels or []:
            assert channel.microscope.objectiveMagnification == expected


def test_custom_description() -> None:
    with ND2File(DATA / "dims_y32x32_custom_meta.nd2") as f:
        expected = {"Short Text": "filled in", "Label": True, "Numeric Value": 0.023}
        assert f.custom_description == expected
    with ND2File(DATA / "cluster.nd2") as f:  # has the chunk, but no fields
        assert f.custom_description == {}


def _form_item(name: str, type_: int, empty: bool = False) -> tuple[str, list]:
    return ("CLxItem", [("eType", type_), ("sName", name), ("bEmpty", empty)])


def test_load_custom_description() -> None:
    # same layout as a NIS-Elements form: fields are keyed by type, so names repeat
    fields = [
        ("CLxText", [_form_item("Name", 3), ("sText", "a")]),
        ("CLxText", [_form_item("Plate", 3), ("sText", "b")]),
        ("CLxLongText", [("CLxText", [_form_item("Notes", 5, True), ("sText", "")])]),
        (
            "CLxSelection",
            [
                _form_item("Mode", 4),
                ("iSelection", 1),
                ("vLabels", [("", "x"), ("", "y")]),
            ],
        ),
        ("CLxDate", [_form_item("Date", 6), ("aDate", 1768818836000)]),
        ("CLxDate", [_form_item("Unset", 6), ("aDate", 2**63 - 1)]),
    ]
    items = [("CLxCustomDescription", [("sName", "form"), ("vData", fields)])]
    assert load_custom_description(items) == {
        "Name": "a",
        "Plate": "b",
        "Notes": None,
        "Mode": "y",
        "Date": datetime.datetime(
            2026, 1, 19, 10, 33, 56, tzinfo=datetime.timezone.utc
        ),
        "Unset": None,
    }


@pytest.mark.parametrize(
    ("mask", "n_comp", "expected"),
    [
        (0x10000000, 1, ["fluorescence", "remainder"]),  # no light bit: keep the rest
        (0, 3, ["brightfield"]),
        (0x104, 1, ["darkfield", "camera"]),  # darkfield is a light path
        (0x100000201, 1, ["fluorescence", "laserScanConfocal", "STED"]),
    ],
)
def test_modality_flags(mask: int, n_comp: int, expected: list[str]) -> None:
    assert ELxModalityMask.flags(mask, n_comp) == expected
