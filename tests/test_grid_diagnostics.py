from __future__ import annotations

import numpy as np
import pytest

from chikasui.core.models import GridDefinition
from chikasui.spatial.grid_diagnostics import (
    build_grid_diagnostic_report,
)


def make_grid(
    *,
    xorigin: float = 100.0,
    yorigin: float = 200.0,
    angrot: float = 0.0,
    crs: str | None = None,
) -> GridDefinition:
    """Create a small structured grid for diagnostics tests."""
    return GridDefinition(
        nlay=1,
        nrow=2,
        ncol=3,
        delr=np.array(
            [10.0, 20.0, 30.0],
            dtype=float,
        ),
        delc=np.array(
            [5.0, 15.0],
            dtype=float,
        ),
        top=np.zeros(
            (2, 3),
            dtype=float,
        ),
        botm=np.zeros(
            (1, 2, 3),
            dtype=float,
        ),
        xorigin=xorigin,
        yorigin=yorigin,
        angrot=angrot,
        crs=crs,
    )


def test_grid_diagnostics_reports_geometry():
    grid = make_grid()

    report = build_grid_diagnostic_report(
        grid,
        source_path="/tmp/model.mfn",
    )

    assert "Model grid diagnostics" in report.text
    assert "Source: /tmp/model.mfn" in report.text
    assert ("Shape: 1 layer(s), 2 row(s), 3 column(s)") in report.text

    assert "Width: 60" in report.text
    assert "Height: 20" in report.text
    assert "Origin: X=100, Y=200" in report.text
    assert "Rotation: 0 degrees" in report.text
    assert "CRS: Not defined" in report.text

    assert "World corners:" in report.text
    assert "lower-left: X=100, Y=200" in report.text
    assert "lower-right: X=160, Y=200" in report.text
    assert "upper-right: X=160, Y=220" in report.text
    assert "upper-left: X=100, Y=220" in report.text

    assert "Selected cell centers:" in report.text
    assert "row=0, column=0:" in report.text
    assert "row=1, column=2:" in report.text

    assert report.maximum_vertex_difference is None


def test_grid_diagnostics_reports_rotated_extent():
    grid = make_grid(
        xorigin=0.0,
        yorigin=0.0,
        angrot=90.0,
    )

    report = build_grid_diagnostic_report(grid)

    assert "Rotation: 90 degrees" in report.text

    assert "lower-left: X=0, Y=0" in report.text

    assert "Extent: X=[-20, " in report.text

    assert "Y=[0, 60]" in report.text


def test_grid_diagnostics_compares_matching_vertices():
    grid = make_grid(angrot=27.5)

    class FakeFloPyGrid:
        pass

    fake = FakeFloPyGrid()
    (
        fake.xvertices,
        fake.yvertices,
    ) = grid.edge_coordinates

    report = build_grid_diagnostic_report(
        grid,
        flopy_grid=fake,
    )

    assert report.maximum_vertex_difference == pytest.approx(0.0)
    assert "FloPy comparison:" in report.text
    assert "Maximum X difference: 0" in report.text
    assert "Maximum Y difference: 0" in report.text
    assert "Result: coordinates agree" in report.text


def test_grid_diagnostics_detects_vertex_difference():
    grid = make_grid()

    chikasui_x, chikasui_y = grid.edge_coordinates

    class FakeFloPyGrid:
        pass

    fake = FakeFloPyGrid()
    fake.xvertices = chikasui_x + 25.0
    fake.yvertices = chikasui_y - 10.0


def test_grid_diagnostics_reports_interpretation_candidates():
    grid = make_grid(
        xorigin=22263.840971255,
        yorigin=44858.956901789,
        angrot=-75.0,
        crs="EPSG:6683",
    )

    report = build_grid_diagnostic_report(grid)

    assert "Georeference interpretation candidates:" in report.text
    assert "current:" in report.text
    assert "opposite rotation:" in report.text
    assert "swapped origin:" in report.text
    assert "swapped origin and opposite rotation:" in report.text
