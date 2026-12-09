from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from chikasui.readers import grid as grid_reader
from chikasui.readers.grid import (
    GridLoadError,
    ModelSelectionError,
    UnsupportedGridTypeError,
    grid_definition_from_flopy,
    load_model_grid,
)


@dataclass
class FakeCrs:
    text: str

    def to_string(self) -> str:
        return self.text


class FakeStructuredGrid:
    grid_type = "structured"

    def __init__(
        self,
        *,
        xoffset: float = 100.0,
        yoffset: float = 200.0,
        angrot: float = 15.0,
        crs=None,
        idomain=None,
    ) -> None:
        self.nlay = 2
        self.nrow = 2
        self.ncol = 3

        self.delr = np.array([10.0, 20.0, 30.0])
        self.delc = np.array([5.0, 15.0])
        self.top = np.zeros(
            (2, 3),
            dtype=float,
        )
        self.botm = np.zeros(
            (2, 2, 3),
            dtype=float,
        )

        self.xoffset = xoffset
        self.yoffset = yoffset
        self.angrot = angrot
        self.crs = crs
        self.idomain = idomain


def test_converts_structured_flopy_grid():
    source = FakeStructuredGrid(
        crs=FakeCrs("EPSG:6677"),
        idomain=np.ones(
            (2, 2, 3),
            dtype=int,
        ),
    )

    grid = grid_definition_from_flopy(source)

    assert grid.nlay == 2
    assert grid.nrow == 2
    assert grid.ncol == 3

    assert np.array_equal(
        grid.delr,
        source.delr,
    )
    assert np.array_equal(
        grid.delc,
        source.delc,
    )
    assert np.array_equal(
        grid.top,
        source.top,
    )
    assert np.array_equal(
        grid.botm,
        source.botm,
    )
    assert np.array_equal(
        grid.idomain,
        source.idomain,
    )

    assert grid.xorigin == pytest.approx(100.0)
    assert grid.yorigin == pytest.approx(200.0)
    assert grid.angrot == pytest.approx(15.0)
    assert grid.crs == "EPSG:6677"


def test_spatial_overrides_take_precedence():
    source = FakeStructuredGrid(
        xoffset=100.0,
        yoffset=200.0,
        angrot=15.0,
        crs=FakeCrs("EPSG:6677"),
    )

    grid = grid_definition_from_flopy(
        source,
        xorigin=1000.0,
        yorigin=2000.0,
        angrot=30.0,
        crs="EPSG:6697",
    )

    assert grid.xorigin == pytest.approx(1000.0)
    assert grid.yorigin == pytest.approx(2000.0)
    assert grid.angrot == pytest.approx(30.0)
    assert grid.crs == "EPSG:6697"


def test_none_idomain_is_preserved():
    source = FakeStructuredGrid(idomain=None)

    grid = grid_definition_from_flopy(source)

    assert grid.idomain is None


def test_crs_string_is_preserved():
    source = FakeStructuredGrid(crs="EPSG:6677")

    grid = grid_definition_from_flopy(source)

    assert grid.crs == "EPSG:6677"


def test_blank_loaded_crs_becomes_none():
    source = FakeStructuredGrid(crs="   ")

    grid = grid_definition_from_flopy(source)

    assert grid.crs is None


def test_rejects_vertex_grid():
    source = FakeStructuredGrid()
    source.grid_type = "vertex"

    with pytest.raises(
        UnsupportedGridTypeError,
        match="structured DIS grids",
    ):
        grid_definition_from_flopy(source)


def test_rejects_unstructured_grid():
    source = FakeStructuredGrid()
    source.grid_type = "unstructured"

    with pytest.raises(
        UnsupportedGridTypeError,
        match="structured DIS grids",
    ):
        grid_definition_from_flopy(source)


def test_rejects_unstructured_grid_by_class_name():
    class FakeUnstructuredGrid:
        pass

    with pytest.raises(
        UnsupportedGridTypeError,
        match="structured DIS grids",
    ):
        grid_definition_from_flopy(FakeUnstructuredGrid())


def test_accepts_structured_grid_by_class_name():
    class FakeStructuredGridWithoutType:
        def __init__(self) -> None:
            self.nlay = 1
            self.nrow = 1
            self.ncol = 1
            self.delr = np.array([10.0])
            self.delc = np.array([5.0])
            self.top = np.zeros((1, 1))
            self.botm = np.zeros((1, 1, 1))
            self.idomain = None
            self.xoffset = 0.0
            self.yoffset = 0.0
            self.angrot = 0.0
            self.crs = None

    grid = grid_definition_from_flopy(FakeStructuredGridWithoutType())

    assert grid.nlay == 1
    assert grid.nrow == 1
    assert grid.ncol == 1


def test_reports_missing_attributes():
    class IncompleteGrid:
        grid_type = "structured"
        nlay = 1

    with pytest.raises(
        GridLoadError,
        match="missing required attributes",
    ):
        grid_definition_from_flopy(IncompleteGrid())


def test_uses_zero_for_missing_spatial_values():
    source = FakeStructuredGrid()

    del source.xoffset
    del source.yoffset
    del source.angrot

    grid = grid_definition_from_flopy(source)

    assert grid.xorigin == pytest.approx(0.0)
    assert grid.yorigin == pytest.approx(0.0)
    assert grid.angrot == pytest.approx(0.0)


def test_nonfinite_spatial_attribute_falls_back():
    source = FakeStructuredGrid(
        xoffset=float("nan"),
        yoffset=float("inf"),
        angrot=float("-inf"),
    )

    grid = grid_definition_from_flopy(source)

    assert grid.xorigin == pytest.approx(0.0)
    assert grid.yorigin == pytest.approx(0.0)
    assert grid.angrot == pytest.approx(0.0)


def test_load_model_grid_uses_classic_loader(
    tmp_path,
    monkeypatch,
):
    name_file = tmp_path / "model.nam"
    name_file.write_text(
        "",
        encoding="utf-8",
    )

    source = FakeStructuredGrid()
    received = {}

    def fake_loader(
        path,
        *,
        version,
    ):
        received["path"] = path
        received["version"] = version
        return source

    monkeypatch.setattr(
        grid_reader,
        "_load_classic_model_grid",
        fake_loader,
    )

    grid = load_model_grid(name_file)

    assert grid.nrow == 2
    assert grid.ncol == 3
    assert received["path"] == name_file
    assert received["version"] == "mf2005"


def test_load_model_grid_uses_mfnwt_for_mfn_file(
    tmp_path,
    monkeypatch,
):
    name_file = tmp_path / "model.mfn"
    name_file.write_text(
        "",
        encoding="utf-8",
    )

    source = FakeStructuredGrid()
    received = {}

    def fake_loader(
        path,
        *,
        version,
    ):
        received["path"] = path
        received["version"] = version
        return source

    monkeypatch.setattr(
        grid_reader,
        "_load_classic_model_grid",
        fake_loader,
    )

    grid = load_model_grid(name_file)

    assert grid.nrow == 2
    assert grid.ncol == 3
    assert received["path"] == name_file
    assert received["version"] == "mfnwt"


def test_load_model_grid_accepts_uppercase_mfn(
    tmp_path,
    monkeypatch,
):
    name_file = tmp_path / "MODEL.MFN"
    name_file.write_text(
        "",
        encoding="utf-8",
    )

    source = FakeStructuredGrid()
    received = {}

    def fake_loader(
        path,
        *,
        version,
    ):
        received["path"] = path
        received["version"] = version
        return source

    monkeypatch.setattr(
        grid_reader,
        "_load_classic_model_grid",
        fake_loader,
    )

    load_model_grid(name_file)

    assert received["version"] == "mfnwt"


def test_load_model_grid_uses_mf6_loader(
    tmp_path,
    monkeypatch,
):
    simulation_file = tmp_path / "mfsim.nam"
    simulation_file.write_text(
        "",
        encoding="utf-8",
    )

    source = FakeStructuredGrid()
    received = {}

    def fake_loader(
        path,
        *,
        model_name,
    ):
        received["path"] = path
        received["model_name"] = model_name
        return source

    monkeypatch.setattr(
        grid_reader,
        "_load_mf6_model_grid",
        fake_loader,
    )

    grid = load_model_grid(
        simulation_file,
        model_name="gwf_model",
    )

    assert grid.nlay == 2
    assert received["path"] == simulation_file
    assert received["model_name"] == "gwf_model"


@pytest.mark.parametrize(
    "file_name",
    [
        "model.nam",
        "model.mfn",
    ],
)
def test_classic_model_rejects_model_name(
    tmp_path,
    file_name,
):
    name_file = tmp_path / file_name
    name_file.write_text(
        "",
        encoding="utf-8",
    )

    with pytest.raises(
        ModelSelectionError,
        match="MODFLOW 6",
    ):
        load_model_grid(
            name_file,
            model_name="model",
        )


def test_missing_model_file_is_rejected(
    tmp_path,
):
    missing = tmp_path / "missing.nam"

    with pytest.raises(
        GridLoadError,
        match="does not exist",
    ):
        load_model_grid(missing)


def test_blank_crs_override_is_rejected():
    source = FakeStructuredGrid()

    with pytest.raises(
        ValueError,
        match="non-empty string",
    ):
        grid_definition_from_flopy(
            source,
            crs=" ",
        )
