import numpy as np
import pytest
from pyproj import CRS
from PySide6.QtWidgets import QFileDialog

from chikasui.core.models import GridDefinition
from chikasui.gui.dialogs.grid_georeference import (
    GridGeoreferenceDialog,
)
from chikasui.readers.georeference import (
    VisualModflowGeoreference,
)


def make_grid(
    *,
    xorigin: float = 0.0,
    yorigin: float = 0.0,
    angrot: float = 0.0,
    crs: str | None = None,
) -> GridDefinition:
    return GridDefinition(
        nlay=1,
        nrow=2,
        ncol=3,
        delr=np.array([10.0, 20.0, 30.0]),
        delc=np.array([5.0, 15.0]),
        top=np.zeros((2, 3)),
        botm=np.zeros((1, 2, 3)),
        xorigin=xorigin,
        yorigin=yorigin,
        angrot=angrot,
        crs=crs,
    )


def test_proposed_grid_uses_form_values(
    qtbot,
):
    original = make_grid()
    dialog = GridGeoreferenceDialog(
        grid=original,
        original_grid=original,
    )
    qtbot.addWidget(dialog)

    dialog.crs_edit.setText("EPSG:6677")
    dialog.xorigin_edit.setText("50000")
    dialog.yorigin_edit.setText("25000")
    dialog.rotation_edit.setText("12.5")

    proposed = dialog.proposed_grid()

    assert proposed.xorigin == pytest.approx(50000.0)
    assert proposed.yorigin == pytest.approx(25000.0)
    assert proposed.angrot == pytest.approx(12.5)
    assert proposed.crs == "EPSG:6677"

    assert np.array_equal(
        proposed.delr,
        original.delr,
    )
    assert np.array_equal(
        proposed.delc,
        original.delc,
    )


def test_proposed_grid_accepts_scientific_notation(
    qtbot,
):
    original = make_grid()
    dialog = GridGeoreferenceDialog(
        grid=original,
        original_grid=original,
    )
    qtbot.addWidget(dialog)

    dialog.xorigin_edit.setText("5.0e4")
    dialog.yorigin_edit.setText("-2.5e4")
    dialog.rotation_edit.setText("1.25e1")

    proposed = dialog.proposed_grid()

    assert proposed.xorigin == pytest.approx(50000.0)
    assert proposed.yorigin == pytest.approx(-25000.0)
    assert proposed.angrot == pytest.approx(12.5)


def test_proposed_grid_rejects_invalid_origin(
    qtbot,
):
    original = make_grid()
    dialog = GridGeoreferenceDialog(
        grid=original,
        original_grid=original,
    )
    qtbot.addWidget(dialog)

    dialog.xorigin_edit.setText("not-a-number")

    with pytest.raises(
        ValueError,
        match="X origin must be a number",
    ):
        dialog.proposed_grid()


def test_blank_crs_becomes_none(
    qtbot,
):
    original = make_grid(crs="EPSG:6677")
    dialog = GridGeoreferenceDialog(
        grid=original,
        original_grid=original,
    )
    qtbot.addWidget(dialog)

    dialog.crs_edit.setText("   ")

    proposed = dialog.proposed_grid()

    assert proposed.crs is None


def test_reset_from_model_restores_original_values(
    qtbot,
):
    original = make_grid(
        xorigin=100.0,
        yorigin=200.0,
        angrot=15.0,
        crs="EPSG:6677",
    )
    current = original.with_spatial_reference(
        xorigin=1000.0,
        yorigin=2000.0,
        angrot=30.0,
        crs="EPSG:6697",
    )

    dialog = GridGeoreferenceDialog(
        grid=current,
        original_grid=original,
    )
    qtbot.addWidget(dialog)

    dialog.reset_from_model()

    assert dialog.crs_edit.text() == "EPSG:6677"
    assert float(dialog.xorigin_edit.text()) == pytest.approx(100.0)
    assert float(dialog.yorigin_edit.text()) == pytest.approx(200.0)
    assert float(dialog.rotation_edit.text()) == pytest.approx(15.0)


def test_extent_fields_are_read_only_single_line(
    qtbot,
):
    grid = make_grid()

    dialog = GridGeoreferenceDialog(
        grid=grid,
        original_grid=grid,
    )
    qtbot.addWidget(dialog)

    assert dialog.current_extent_edit.isReadOnly()
    assert dialog.proposed_extent_edit.isReadOnly()

    assert "\n" not in dialog.current_extent_edit.text()
    assert "\n" not in dialog.proposed_extent_edit.text()

    assert dialog.current_extent_edit.text().startswith("X [")
    assert "Y [" in (dialog.current_extent_edit.text())


def test_extent_preview_updates_from_form_values(
    qtbot,
):
    grid = make_grid()

    dialog = GridGeoreferenceDialog(
        grid=grid,
        original_grid=grid,
    )
    qtbot.addWidget(dialog)

    current_text = dialog.current_extent_edit.text()

    dialog.xorigin_edit.setText("50000")
    dialog.yorigin_edit.setText("25000")
    dialog.rotation_edit.setText("0")

    dialog._update_extent_preview()

    proposed_text = dialog.proposed_extent_edit.text()

    assert proposed_text != current_text
    assert proposed_text.startswith("X [50000")
    assert "Y [25000" in proposed_text


def test_invalid_extent_preview_shows_error(
    qtbot,
):
    grid = make_grid()

    dialog = GridGeoreferenceDialog(
        grid=grid,
        original_grid=grid,
    )
    qtbot.addWidget(dialog)

    dialog.xorigin_edit.setText("invalid")

    dialog._update_extent_preview()

    assert "X origin must be a number" in dialog.proposed_extent_edit.text()


def test_load_mfw_displays_crs_name(
    qtbot,
    tmp_path,
    monkeypatch,
):
    mfw_path = tmp_path / "kadena.mfw"

    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        lambda *args, **kwargs: (
            str(mfw_path),
            "",
        ),
    )

    georeference = VisualModflowGeoreference(
        mfw_path=mfw_path,
        xorigin=22263.840971255,
        yorigin=44858.956901789,
        zorigin=-0.0005,
        rotation=75.0,
        prj_path=(tmp_path / "kadena.prj"),
        crs_wkt=CRS.from_epsg(6683).to_wkt(),
    )

    monkeypatch.setattr(
        ("chikasui.gui.dialogs.grid_georeference.load_visual_modflow_georeference"),
        lambda path: georeference,
    )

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

    dialog = GridGeoreferenceDialog(
        grid=grid,
        original_grid=grid,
    )
    qtbot.addWidget(dialog)

    dialog.load_mfw()

    assert dialog.crs_edit.text() == ("EPSG:6683")
    assert dialog._loaded_crs_definition is not None

    assert float(dialog.xorigin_edit.text()) == pytest.approx(
        25217.178252814,
        abs=0.01,
    )
    assert float(dialog.yorigin_edit.text()) == pytest.approx(
        33836.952115124,
        abs=0.01,
    )
    assert float(dialog.rotation_edit.text()) == pytest.approx(15.0)


def test_dialog_reopened_with_wkt_uses_short_crs_name(
    qtbot,
):
    crs_wkt = CRS.from_epsg(6683).to_wkt()

    grid = make_grid(crs=crs_wkt)

    dialog = GridGeoreferenceDialog(
        grid=grid,
        original_grid=grid,
    )
    qtbot.addWidget(dialog)

    assert dialog.crs_edit.text() == ("EPSG:6683")
    assert dialog._loaded_crs_definition == crs_wkt
    assert not dialog.crs_edit.isModified()

    proposed = dialog.proposed_grid()

    assert proposed.crs == crs_wkt
