from pathlib import Path

import numpy as np
import pytest

from chikasui.core.models import GridDefinition
from chikasui.readers.georeference import (
    GeoreferenceLoadError,
    VisualModflowGeoreference,
    load_visual_modflow_georeference,
)

MFW_TEXT = """\
ORIG 22263.840971255 44858.956901789 -0.0005
ROTZ 75.0
PRJ_FILE "kadena.prj"
"""

PRJ_TEXT = """\
PROJCS["JGD2011_Japan_Plane_Rectangular_CS_XV",
GEOGCS["GCS_JGD2011",
DATUM["D_Japanese_Geodetic_Datum_2011",
SPHEROID["GRS_1980",6378137,298.257222101]],
PRIMEM["Greenwich",0],
UNIT["Degree",0.017453292519943295]],
PROJECTION["Transverse_Mercator"],
PARAMETER["latitude_of_origin",26],
PARAMETER["central_meridian",127.5],
PARAMETER["scale_factor",0.9999],
PARAMETER["false_easting",0],
PARAMETER["false_northing",0],
UNIT["Meter",1]]
"""


def make_kadena_converted_grid() -> GridDefinition:
    """Create the Kadena grid using the MFW-to-grid conversion."""
    grid = GridDefinition(
        nlay=1,
        nrow=229,
        ncol=185,
        delr=np.full(
            185,
            49.95455,
            dtype=float,
        ),
        delc=np.full(
            229,
            49.8289,
            dtype=float,
        ),
        top=np.zeros(
            (229, 185),
            dtype=float,
        ),
        botm=np.zeros(
            (1, 229, 185),
            dtype=float,
        ),
    )

    georeference = VisualModflowGeoreference(
        mfw_path=Path("kadena.mfw"),
        xorigin=22263.840971255,
        yorigin=44858.956901789,
        zorigin=-0.0005,
        rotation=75.0,
        prj_path=None,
        crs_wkt=None,
    )

    return georeference.apply_to_grid(grid)


def test_loads_visual_modflow_georeference(
    tmp_path,
):
    mfw_path = tmp_path / "kadena.mfw"
    prj_path = tmp_path / "kadena.prj"

    mfw_path.write_text(
        MFW_TEXT,
        encoding="utf-8",
    )
    prj_path.write_text(
        PRJ_TEXT,
        encoding="utf-8",
    )

    result = load_visual_modflow_georeference(mfw_path)

    assert result.xorigin == pytest.approx(22263.840971255)
    assert result.yorigin == pytest.approx(44858.956901789)
    assert result.zorigin == pytest.approx(-0.0005)
    assert result.rotation == pytest.approx(75.0)
    assert result.prj_path == prj_path
    assert result.crs_display_name == ("JGD2011_Japan_Plane_Rectangular_CS_XV")
    assert result.crs is not None
    assert "PROJCRS[" in result.crs


def test_rejects_missing_origin(
    tmp_path,
):
    path = tmp_path / "invalid.mfw"
    path.write_text(
        "ROTZ 75.0\n",
        encoding="utf-8",
    )

    with pytest.raises(
        GeoreferenceLoadError,
        match="ORIG",
    ):
        load_visual_modflow_georeference(path)


def test_rejects_missing_projection_file(
    tmp_path,
):
    path = tmp_path / "kadena.mfw"
    path.write_text(
        MFW_TEXT,
        encoding="utf-8",
    )

    with pytest.raises(
        GeoreferenceLoadError,
        match="does not exist",
    ):
        load_visual_modflow_georeference(path)


def test_applies_mfw_grid_frame_conversion():
    converted = make_kadena_converted_grid()

    assert converted.angrot == pytest.approx(15.0)
    assert converted.xorigin == pytest.approx(
        25217.178252814,
        abs=0.01,
    )
    assert converted.yorigin == pytest.approx(
        33836.952115124,
        abs=0.01,
    )

    assert converted.width == pytest.approx(
        9241.5918168999,
        abs=0.01,
    )
    assert converted.height == pytest.approx(
        11410.819111243,
        abs=0.01,
    )


@pytest.mark.parametrize(
    (
        "row",
        "column",
        "expected_x",
        "expected_y",
    ),
    [
        (
            119,
            71,
            27255.038842767,
            40031.736390571,
        ),
        (
            208,
            146,
            32021.771664,
            36717.76431132,
        ),
        (
            0,
            134,
            28760.235759001,
            46573.867300175,
        ),
    ],
)
def test_converted_grid_matches_gms_cell_centers(
    row,
    column,
    expected_x,
    expected_y,
):
    converted = make_kadena_converted_grid()

    x, y = converted.cell_center(
        row,
        column,
    )

    assert x == pytest.approx(
        expected_x,
        abs=0.01,
    )
    assert y == pytest.approx(
        expected_y,
        abs=0.01,
    )
