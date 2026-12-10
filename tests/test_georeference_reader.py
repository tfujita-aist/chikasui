import pytest

from chikasui.readers.georeference import (
    GeoreferenceLoadError,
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
