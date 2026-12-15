import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QProcess
from PySide6.QtWidgets import (
    QDialog,
    QMessageBox,
)

from chikasui.core.models import GridDefinition
from chikasui.gui.main_window import (
    BACKGROUND_NONE_KEY,
    MainWindow,
    format_view_orientation,
)
from chikasui.gui.map_canvas import (
    CellInspection,
    MapViewState,
)
from chikasui.readers.modpath import (
    EndpointResult,
    PathlineResult,
)
from chikasui.spatial.tile_mosaic import (
    TileMosaic,
)
from chikasui.spatial.tile_provider import (
    TileProvider,
)
from chikasui.spatial.tiles import (
    TileRange,
    tile_range_extent,
)
from chikasui.visualization.value_filter import (
    ValueFilterMode,
)
from chikasui.visualization.view_state import View2DState, ViewPlane


def make_grid(
    *,
    nrow: int = 2,
    ncol: int = 3,
) -> GridDefinition:
    return GridDefinition(
        nlay=1,
        nrow=nrow,
        ncol=ncol,
        delr=np.full(
            ncol,
            10.0,
            dtype=float,
        ),
        delc=np.full(
            nrow,
            10.0,
            dtype=float,
        ),
        top=np.zeros(
            (nrow, ncol),
            dtype=float,
        ),
        botm=np.zeros(
            (1, nrow, ncol),
            dtype=float,
        ),
        xorigin=100.0,
        yorigin=200.0,
        angrot=15.0,
        crs="EPSG:6677",
    )


TEST_BACKGROUND_PROVIDER = TileProvider(
    id="test-provider",
    name="Test Provider",
    url_template=("https://example.com/{z}/{x}/{y}.png"),
    minimum_zoom=0,
    maximum_zoom=22,
    attribution="Test attribution",
    terms_url="https://example.com/terms",
    image_format="png",
)


def add_test_background_provider(
    window: MainWindow,
) -> None:
    """Register the test tile provider in one MainWindow."""
    provider = TEST_BACKGROUND_PROVIDER

    window.tile_providers[provider.id] = provider

    if window.background_combo.findData(provider.id) < 0:
        window.background_combo.addItem(
            provider.name,
            provider.id,
        )


def make_background_mosaic() -> TileMosaic:
    tile_range = TileRange(
        zoom=5,
        minimum_x=28,
        maximum_x=28,
        minimum_y=12,
        maximum_y=12,
    )

    image = np.zeros(
        (256, 256, 4),
        dtype=np.uint8,
    )
    image[:, :, 3] = 255

    return TileMosaic(
        image=image,
        extent=tile_range_extent(tile_range),
        tile_range=tile_range,
        provider=(TEST_BACKGROUND_PROVIDER),
    )


class FakeArrayResult:
    def __init__(
        self,
        array: np.ndarray,
    ) -> None:
        self.array = np.asarray(
            array,
            dtype=float,
        )
        self.metadata = SimpleNamespace(label="Test result")

    def get_array(
        self,
        _time: float,
    ) -> np.ndarray:
        return self.array


def test_invalid_manual_range_is_restored(
    qtbot,
):
    window = MainWindow()
    qtbot.addWidget(window)

    window._active_custom_scale_id = None
    window._updating_color_controls = True

    try:
        window._set_checkbox_value(
            window.log_check,
            False,
        )
        window._set_checkbox_value(
            window.auto_range_check,
            False,
        )

        window._color_scale.minimum = 0.0
        window._color_scale.maximum = 1.0
        window._color_scale.logarithmic = False

        window._set_spinbox_value(
            window.minimum_spin,
            0.8,
        )
        window._set_spinbox_value(
            window.maximum_spin,
            0.5,
        )
    finally:
        window._updating_color_controls = False

    window._update_color_range_controls()
    window._commit_color_range()

    assert window.minimum_spin.value() == pytest.approx(0.0)
    assert window.maximum_spin.value() == pytest.approx(1.0)


def test_invalid_log_scale_toggle_is_restored(
    qtbot,
):
    window = MainWindow()
    qtbot.addWidget(window)

    # MainWindow restores the previous application state during
    # construction. Establish the exact built-in state required
    # by this test before emitting the toggle signal.
    window._active_custom_scale_id = None
    window._updating_color_controls = True

    try:
        window._set_checkbox_value(
            window.log_check,
            False,
        )
        window._set_checkbox_value(
            window.auto_range_check,
            False,
        )
        window._set_spinbox_value(
            window.minimum_spin,
            0.0,
        )
        window._set_spinbox_value(
            window.maximum_spin,
            1.0,
        )

        window._color_scale.minimum = 0.0
        window._color_scale.maximum = 1.0
        window._color_scale.logarithmic = False
        window._builtin_auto_range = False
    finally:
        window._updating_color_controls = False

    window._update_color_range_controls()

    assert not window.log_check.isChecked()
    assert not window.auto_range_check.isChecked()
    assert window.minimum_spin.value() == pytest.approx(0.0)
    assert window.maximum_spin.value() == pytest.approx(1.0)

    # This changes False to True, so toggled is emitted and
    # _commit_log_scale() must reject the nonpositive minimum.
    window.log_check.setChecked(True)

    assert not window.log_check.isChecked()
    assert window._color_scale.logarithmic is False
    assert window.minimum_spin.value() == pytest.approx(0.0)
    assert window.maximum_spin.value() == pytest.approx(1.0)


def test_refresh_view_ignores_pathline_result(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)

    window.result = PathlineResult(
        path=Path("model.pth"),
        particles=[
            np.array(
                [(1,)],
                dtype=[("particleid", int)],
            ),
        ],
    )

    window.refresh_view()


def test_refresh_view_ignores_endpoint_result(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)

    window.result = EndpointResult(
        path=Path("model.ept"),
        endpoints=np.array(
            [(1,)],
            dtype=[("particleid", int)],
        ),
    )

    window.refresh_view()


def test_external_process_runs_asynchronously(
    qtbot,
    tmp_path,
):
    window = MainWindow()
    qtbot.addWidget(window)

    finished = []

    window.process.finished.connect(
        lambda exit_code, exit_status: finished.append((exit_code, exit_status))
    )

    window._start_external_process(
        executable=sys.executable,
        workspace=str(tmp_path),
        arguments=[
            "-c",
            (
                "import sys; "
                "print('test stdout', flush=True); "
                "print('test stderr', file=sys.stderr, flush=True)"
            ),
        ],
    )

    assert window.process.state() in {
        QProcess.Starting,
        QProcess.Running,
    }

    assert not window.run_action.isEnabled()
    assert window.stop_action.isEnabled()

    qtbot.waitUntil(
        lambda: len(finished) == 1,
        timeout=5000,
    )

    exit_code, exit_status = finished[0]

    assert exit_code == 0
    assert exit_status == QProcess.NormalExit
    assert window.process.state() == QProcess.NotRunning
    assert window.run_action.isEnabled()
    assert not window.stop_action.isEnabled()

    log_text = window.log.toPlainText()

    assert "test stdout" in log_text
    assert "test stderr" in log_text
    assert "Process finished" in log_text


def test_external_process_reports_nonzero_exit(
    qtbot,
    tmp_path,
):
    window = MainWindow()
    qtbot.addWidget(window)

    finished = []

    window.process.finished.connect(
        lambda exit_code, exit_status: finished.append((exit_code, exit_status))
    )

    window._start_external_process(
        executable=sys.executable,
        workspace=str(tmp_path),
        arguments=[
            "-c",
            "raise SystemExit(7)",
        ],
    )

    qtbot.waitUntil(
        lambda: len(finished) == 1,
        timeout=5000,
    )

    exit_code, exit_status = finished[0]

    assert exit_code == 7
    assert exit_status == QProcess.NormalExit
    assert window.run_action.isEnabled()
    assert not window.stop_action.isEnabled()

    log_text = window.log.toPlainText()

    assert "Exit code: 7" in log_text


def test_external_process_reports_startup_error(
    qtbot,
    tmp_path,
):
    window = MainWindow()
    qtbot.addWidget(window)

    errors = []

    window.process.errorOccurred.connect(lambda error: errors.append(error))

    missing_executable = tmp_path / "missing-chikasui-test-executable"

    window._start_external_process(
        executable=str(missing_executable),
        workspace=str(tmp_path),
    )

    qtbot.waitUntil(
        lambda: len(errors) == 1,
        timeout=5000,
    )

    assert window.process.state() == QProcess.NotRunning
    assert window.run_action.isEnabled()
    assert not window.stop_action.isEnabled()

    log_text = window.log.toPlainText()

    assert "Process error" in log_text


def test_second_process_is_not_started_while_running(
    qtbot,
    tmp_path,
):
    window = MainWindow()
    qtbot.addWidget(window)

    window._start_external_process(
        executable=sys.executable,
        workspace=str(tmp_path),
        arguments=[
            "-c",
            "import time; time.sleep(2)",
        ],
    )

    qtbot.waitUntil(
        lambda: window.process.state() == QProcess.Running,
        timeout=5000,
    )

    process_id = window.process.processId()

    window._start_external_process(
        executable=sys.executable,
        workspace=str(tmp_path),
        arguments=[
            "-c",
            "print('second process')",
        ],
    )

    assert window.process.processId() == process_id

    window.process.kill()

    qtbot.waitUntil(
        lambda: window.process.state() == QProcess.NotRunning,
        timeout=5000,
    )


def test_stop_external_terminates_running_process(
    qtbot,
    tmp_path,
):
    window = MainWindow()
    qtbot.addWidget(window)

    window._start_external_process(
        executable=sys.executable,
        workspace=str(tmp_path),
        arguments=[
            "-c",
            "import time; time.sleep(30)",
        ],
    )

    qtbot.waitUntil(
        lambda: window.process.state() == QProcess.Running,
        timeout=5000,
    )

    window.stop_external()

    qtbot.waitUntil(
        lambda: window.process.state() == QProcess.NotRunning,
        timeout=5000,
    )

    assert window.run_action.isEnabled()
    assert not window.stop_action.isEnabled()


def test_grid_matches_current_result(
    qtbot,
):
    window = MainWindow()
    qtbot.addWidget(window)

    window.result = FakeArrayResult(np.zeros((1, 2, 3)))
    window.time_combo.addItem(
        "0",
        0.0,
    )

    assert window._grid_matches_current_result(make_grid())


def test_grid_rejects_mismatched_result_shape(
    qtbot,
    monkeypatch,
):
    window = MainWindow()
    qtbot.addWidget(window)

    window.result = FakeArrayResult(np.zeros((1, 4, 5)))
    window.time_combo.addItem(
        "0",
        0.0,
    )

    warnings = []

    monkeypatch.setattr(
        "chikasui.gui.main_window.QMessageBox.warning",
        lambda *args, **kwargs: warnings.append(args) or QMessageBox.Ok,
    )

    assert not window._grid_matches_current_result(make_grid())
    assert len(warnings) == 1


def test_grid_labels_show_loaded_grid(
    qtbot,
    tmp_path,
):
    window = MainWindow()
    qtbot.addWidget(window)

    grid_path = tmp_path / "model.nam"
    window.model_grid = make_grid()
    window.model_grid_path = grid_path
    window.model_grid_model_name = "gwf_model"

    window._update_grid_labels()

    assert window.grid_file_label.text() == (f"{grid_path}\nModel: gwf_model")
    assert window.grid_shape_label.text() == ("1 layer(s), 2 row(s), 3 column(s)")
    assert window.grid_crs_label.text() == "EPSG:6677"
    assert window.grid_origin_label.text() == "X=100, Y=200"
    assert window.grid_rotation_label.text() == "15°"


def test_grid_labels_show_empty_state(
    qtbot,
):
    window = MainWindow()
    qtbot.addWidget(window)

    window.model_grid = None
    window.model_grid_path = None
    window.model_grid_model_name = None

    window._update_grid_labels()

    assert window.grid_file_label.text() == "None"
    assert window.grid_shape_label.text() == "—"
    assert window.grid_crs_label.text() == "—"
    assert window.grid_origin_label.text() == "—"
    assert window.grid_rotation_label.text() == "—"


def test_clear_model_grid(
    qtbot,
    tmp_path,
    monkeypatch,
):
    window = MainWindow()
    qtbot.addWidget(window)

    window.model_grid = make_grid()
    window.original_model_grid = window.model_grid
    window.model_grid_path = tmp_path / "model.nam"
    window.model_grid_model_name = "gwf_model"
    window.clear_grid_action.setEnabled(True)
    window.background_mosaic = make_background_mosaic()
    window.grid_diagnostics_action.setEnabled(True)

    refresh_calls = []

    monkeypatch.setattr(
        window,
        "refresh_view",
        lambda: refresh_calls.append(True),
    )

    window.clear_model_grid()

    assert window.model_grid is None
    assert window.original_model_grid is None
    assert not (window.georeference_grid_action.isEnabled())
    assert window.model_grid_path is None
    assert window.model_grid_model_name is None
    assert not (window.clear_grid_action.isEnabled())
    assert window.grid_file_label.text() == "None"
    assert refresh_calls == [True]
    assert window.background_mosaic is None
    assert not (window.refresh_background_button.isEnabled())
    assert not (window.grid_diagnostics_action.isEnabled())


def test_refresh_view_passes_model_grid(
    qtbot,
    monkeypatch,
):
    window = MainWindow()
    qtbot.addWidget(window)

    grid = make_grid()
    window.model_grid = grid
    window.result = FakeArrayResult(
        np.arange(
            6,
            dtype=float,
        ).reshape(1, 2, 3)
    )

    window.time_combo.clear()
    window.time_combo.addItem(
        "0",
        0.0,
    )
    window.layer_spin.setMaximum(1)
    window.layer_spin.setValue(1)

    show_array_calls = []

    monkeypatch.setattr(
        window.canvas,
        "show_array",
        lambda *args, **kwargs: show_array_calls.append((args, kwargs)),
    )

    window.refresh_view()

    assert len(show_array_calls) == 1

    _args, kwargs = show_array_calls[0]

    assert kwargs["grid"] is grid
    assert kwargs["title"].startswith("Test result")


def test_refresh_view_passes_no_grid_by_default(
    qtbot,
    monkeypatch,
):
    window = MainWindow()
    qtbot.addWidget(window)

    window.model_grid = None
    window.result = FakeArrayResult(
        np.arange(
            6,
            dtype=float,
        ).reshape(1, 2, 3)
    )

    window.time_combo.clear()
    window.time_combo.addItem(
        "0",
        0.0,
    )
    window.layer_spin.setMaximum(1)
    window.layer_spin.setValue(1)

    show_array_calls = []

    monkeypatch.setattr(
        window.canvas,
        "show_array",
        lambda *args, **kwargs: show_array_calls.append((args, kwargs)),
    )

    window.refresh_view()

    assert len(show_array_calls) == 1

    _args, kwargs = show_array_calls[0]

    assert kwargs["grid"] is None


def test_apply_georeferenced_grid(
    qtbot,
    monkeypatch,
):
    window = MainWindow()
    qtbot.addWidget(window)

    original = make_grid()
    updated = original.with_spatial_reference(
        xorigin=50000.0,
        yorigin=25000.0,
        angrot=12.5,
        crs="EPSG:6677",
    )

    window.model_grid = original
    window.original_model_grid = original
    window.result = FakeArrayResult(np.zeros((1, 2, 3)))
    window.time_combo.clear()
    window.time_combo.addItem(
        "0",
        0.0,
    )

    refresh_calls = []

    monkeypatch.setattr(
        window,
        "refresh_view",
        lambda: refresh_calls.append(True),
    )

    window._apply_georeferenced_grid(updated)

    assert window.model_grid is updated
    assert window.original_model_grid is original
    assert window.grid_crs_label.text() == "EPSG:6677"
    assert window.grid_origin_label.text() == "X=50000, Y=25000"
    assert window.grid_rotation_label.text() == "12.5°"
    assert refresh_calls == [True]


def test_background_selection_updates_controls(
    qtbot,
    monkeypatch,
):
    window = MainWindow()
    qtbot.addWidget(window)

    add_test_background_provider(window)

    provider_index = window.background_combo.findData(TEST_BACKGROUND_PROVIDER.id)
    assert provider_index >= 0

    window.background_combo.setCurrentIndex(provider_index)

    assert window.background_opacity_spin.isEnabled()
    assert not (window.refresh_background_button.isEnabled())

    window.model_grid = make_grid()

    scheduled_requests = []

    monkeypatch.setattr(
        window,
        "_schedule_background_update",
        lambda viewport: scheduled_requests.append(viewport),
    )

    window._on_background_changed(provider_index)

    assert window.refresh_background_button.isEnabled()
    assert len(scheduled_requests) == 1

    none_index = window.background_combo.findData(BACKGROUND_NONE_KEY)

    window.background_mosaic = make_background_mosaic()
    window.background_combo.setCurrentIndex(none_index)

    assert window.background_mosaic is None
    assert not (window.background_opacity_spin.isEnabled())


def test_refresh_background_map_applies_mosaic(
    qtbot,
    monkeypatch,
):
    window = MainWindow()
    qtbot.addWidget(window)

    add_test_background_provider(window)

    window.model_grid = make_grid()
    mosaic = make_background_mosaic()

    provider_index = window.background_combo.findData(TEST_BACKGROUND_PROVIDER.id)
    assert provider_index >= 0

    blocked = window.background_combo.blockSignals(True)
    window.background_combo.setCurrentIndex(provider_index)
    window.background_combo.blockSignals(blocked)

    window.background_mosaic = None

    monkeypatch.setattr(
        window,
        "_tile_range_for_current_viewport",
        lambda: mosaic.tile_range,
    )

    started_workers = []

    monkeypatch.setattr(
        window._background_thread_pool,
        "start",
        lambda worker: started_workers.append(worker),
    )

    window.refresh_background_map()

    assert len(started_workers) == 1

    worker = started_workers[0]

    assert worker.provider.id == TEST_BACKGROUND_PROVIDER.id
    assert worker.tile_range == mosaic.tile_range


def test_refresh_view_passes_background(
    qtbot,
    monkeypatch,
):
    window = MainWindow()
    qtbot.addWidget(window)

    add_test_background_provider(window)

    window._apply_default_display_settings()

    grid = make_grid()
    mosaic = make_background_mosaic()

    window.model_grid = grid
    window.background_mosaic = mosaic
    window.result = FakeArrayResult(
        np.arange(
            6,
            dtype=float,
        ).reshape(1, 2, 3)
    )

    provider_index = window.background_combo.findData(TEST_BACKGROUND_PROVIDER.id)
    assert provider_index >= 0

    window.background_combo.setCurrentIndex(provider_index)
    window.background_opacity_spin.setValue(65)

    window.time_combo.clear()
    window.time_combo.addItem(
        "0",
        0.0,
    )
    window.layer_spin.setMaximum(1)
    window.layer_spin.setValue(1)

    show_array_calls = []

    monkeypatch.setattr(
        window.canvas,
        "show_array",
        lambda *args, **kwargs: show_array_calls.append((args, kwargs)),
    )

    window.refresh_view()

    assert len(show_array_calls) == 1

    _args, kwargs = show_array_calls[0]

    assert kwargs["background"] is mosaic
    assert kwargs["background_opacity"] == pytest.approx(0.65)


def test_grid_diagnostics_action_starts_disabled(
    qtbot,
):
    window = MainWindow()
    qtbot.addWidget(window)

    assert not (window.grid_diagnostics_action.isEnabled())


def test_show_grid_diagnostics_writes_run_log(
    qtbot,
):
    window = MainWindow()
    qtbot.addWidget(window)

    window.model_grid = make_grid()
    window.model_grid_path = Path("/tmp/model.mfn")
    window.grid_diagnostics_action.setEnabled(True)

    window.show_grid_diagnostics()

    log_text = window.log.toPlainText()

    assert "Model grid diagnostics" in log_text
    assert "World corners:" in log_text
    assert "Selected cell centers:" in log_text
    assert window.tabs.currentWidget() is window.log


def test_cell_status_uses_modflow_one_based_indices(
    qtbot,
):
    window = MainWindow()
    qtbot.addWidget(window)

    window.layer_spin.setValue(2)

    window._show_cell_status(
        CellInspection(
            row=119,
            column=71,
            value=1.0,
            world_x=27255.038842767,
            world_y=40031.736390571,
            display_x=0.0,
            display_y=0.0,
            selected=True,
        )
    )

    message = window.statusBar().currentMessage()

    assert "Selected:" in message
    assert "Layer=2" in message
    assert "Row=120" in message
    assert "Column=72" in message
    assert "Value=1" in message
    assert "X=27255.038843" in message
    assert "Y=40031.736391" in message


def test_cell_status_includes_geographic_coordinates(
    qtbot,
):
    window = MainWindow()
    qtbot.addWidget(window)

    window.model_grid = make_grid()
    window.model_grid = window.model_grid.with_spatial_reference(
        xorigin=25217.178252814,
        yorigin=33836.952115124,
        angrot=15.0,
        crs="EPSG:6683",
    )
    window.layer_spin.setValue(2)

    window._show_cell_status(
        CellInspection(
            row=119,
            column=71,
            value=1.0,
            world_x=27255.038842767,
            world_y=40031.736390571,
            display_x=0.0,
            display_y=0.0,
            selected=True,
        )
    )

    message = window.statusBar().currentMessage()

    assert "Selected: Layer=2" in message
    assert "Row=120" in message
    assert "Column=72" in message
    assert "X=27255.038843" in message
    assert "Y=40031.736391" in message
    assert "Lon=" in message
    assert "Lat=" in message
    assert "Lon/Lat unavailable" not in message


def test_cell_geographic_text_converts_to_epsg4326(
    qtbot,
):
    window = MainWindow()
    qtbot.addWidget(window)

    grid = make_grid()
    window.model_grid = grid.with_spatial_reference(
        xorigin=25217.178252814,
        yorigin=33836.952115124,
        angrot=15.0,
        crs="EPSG:6683",
    )

    text = window._cell_geographic_text(
        27255.038842767,
        40031.736390571,
    )

    assert text is not None
    assert text.startswith("Lon=")
    assert ", Lat=" in text


def test_cell_status_omits_geographic_coordinates_without_crs(
    qtbot,
):
    window = MainWindow()
    qtbot.addWidget(window)

    grid = make_grid()
    window.model_grid = grid.with_spatial_reference(
        xorigin=0.0,
        yorigin=0.0,
        angrot=0.0,
        crs=None,
    )

    window._show_cell_status(
        CellInspection(
            row=0,
            column=0,
            value=1.0,
            world_x=5.0,
            world_y=17.5,
            display_x=5.0,
            display_y=17.5,
            selected=False,
        )
    )

    message = window.statusBar().currentMessage()

    assert "Cell:" in message
    assert "Lon=" not in message
    assert "Lat=" not in message
    assert "unavailable" not in message


def test_cell_status_preserves_no_data_display(
    qtbot,
):
    window = MainWindow()
    qtbot.addWidget(window)

    window.model_grid = make_grid()

    window._show_cell_status(
        CellInspection(
            row=0,
            column=0,
            value=np.nan,
            world_x=105.0,
            world_y=217.5,
            display_x=105.0,
            display_y=217.5,
            selected=False,
        )
    )

    message = window.statusBar().currentMessage()

    assert "Value=No data" in message


def test_background_combo_loads_configured_providers(
    qtbot,
    tmp_path,
    monkeypatch,
):
    path = tmp_path / "tile_providers.json"

    path.write_text(
        """
        {
          "providers": [
            {
              "id": "test-provider",
              "name": "Test Provider",
              "url_template": "https://example.com/{z}/{x}/{y}.png",
              "minimum_zoom": 0,
              "maximum_zoom": 20,
              "tile_size": 256,
              "image_format": "png",
              "attribution": "Test",
              "terms_url": "https://example.com/terms"
            }
          ]
        }
        """,
        encoding="utf-8",
    )

    monkeypatch.setenv(
        "CHIKASUI_TILE_PROVIDERS",
        str(path),
    )

    window = MainWindow()
    qtbot.addWidget(window)

    assert window.background_combo.findData("test-provider") >= 0


def test_background_combo_has_only_none_without_configuration(
    qtbot,
    monkeypatch,
):
    monkeypatch.delenv(
        "CHIKASUI_TILE_PROVIDERS",
        raising=False,
    )

    window = MainWindow()
    qtbot.addWidget(window)

    assert window.background_combo.count() == 1
    assert window.background_combo.itemData(0) == BACKGROUND_NONE_KEY


def test_result_summary_action_starts_disabled(
    qtbot,
):
    window = MainWindow()
    qtbot.addWidget(window)

    assert not (window.result_summary_action.isEnabled())


def test_show_result_summary_opens_dialog(
    qtbot,
    monkeypatch,
):
    window = MainWindow()
    qtbot.addWidget(window)

    window.result = FakeArrayResult(
        np.arange(
            6,
            dtype=float,
        ).reshape(
            1,
            2,
            3,
        )
    )

    window.result.metadata.path = Path("/tmp/result.ucn")
    window.result.metadata.kind = "MT3D concentration"
    window.result.metadata.label = "Concentration"
    window.result.metadata.times = (0.0,)
    window.result.metadata.shape = (
        1,
        2,
        3,
    )
    window.result.metadata.precision = "single"

    window.current_array = np.arange(
        6,
        dtype=float,
    ).reshape(
        2,
        3,
    )
    window.time_combo.clear()
    window.time_combo.addItem(
        "0",
        0.0,
    )
    window.layer_spin.setValue(1)

    created = []

    class FakeDialog:
        def __init__(
            self,
            **kwargs,
        ):
            created.append(kwargs)

        def exec(
            self,
        ):
            return 0

    monkeypatch.setattr(
        ("chikasui.gui.main_window.ResultSummaryDialog"),
        FakeDialog,
    )

    window.show_result_summary()

    assert len(created) == 1
    assert created[0]["current_layer"] == 1
    assert created[0]["current_statistics"].valid_count == 6


def test_value_filter_controls_start_disabled(
    qtbot,
):
    window = MainWindow()
    qtbot.addWidget(window)

    assert not (window.value_filter_check.isChecked())
    assert not (window.value_filter_mode_combo.isEnabled())
    assert not (window.value_filter_minimum_edit.isEnabled())
    assert not (window.value_filter_maximum_edit.isEnabled())


def test_enabling_value_filter_enables_controls(
    qtbot,
):
    window = MainWindow()
    qtbot.addWidget(window)

    window.value_filter_check.setChecked(True)

    assert window.value_filter_mode_combo.isEnabled()
    assert window.value_filter_minimum_edit.isEnabled()
    assert window.value_filter_maximum_edit.isEnabled()


def test_current_value_filter_reads_controls(
    qtbot,
):
    window = MainWindow()
    qtbot.addWidget(window)

    window.value_filter_check.setChecked(True)
    window.value_filter_minimum_edit.setText("1e-7")
    window.value_filter_maximum_edit.setText("1e-3")

    outside_index = window.value_filter_mode_combo.findData(ValueFilterMode.KEEP_OUTSIDE.value)
    window.value_filter_mode_combo.setCurrentIndex(outside_index)

    visibility_filter = window._current_value_filter()

    assert visibility_filter.enabled
    assert visibility_filter.mode == ValueFilterMode.KEEP_OUTSIDE
    assert visibility_filter.minimum == pytest.approx(1.0e-7)
    assert visibility_filter.maximum == pytest.approx(1.0e-3)


def test_refresh_view_applies_value_filter(
    qtbot,
    monkeypatch,
):
    window = MainWindow()
    qtbot.addWidget(window)
    window._apply_default_display_settings()

    window.result = FakeArrayResult(
        np.array(
            [
                [
                    [
                        1.0e-8,
                        1.0e-7,
                        1.0e-6,
                    ],
                    [
                        1.0e-5,
                        1.0e-4,
                        1.0e-3,
                    ],
                ]
            ],
            dtype=float,
        )
    )

    window.time_combo.clear()
    window.time_combo.addItem(
        "0",
        0.0,
    )
    window.layer_spin.setRange(
        1,
        1,
    )

    window.value_filter_check.setChecked(True)
    window.value_filter_minimum_edit.setText("1e-7")
    window.value_filter_maximum_edit.setText("")

    calls = []

    monkeypatch.setattr(
        window.canvas,
        "show_array",
        lambda values, **kwargs: calls.append(np.asarray(values)),
    )

    window.refresh_view()

    assert len(calls) == 1

    rendered = calls[0]

    assert np.isnan(rendered[0, 0])
    assert rendered[0, 1] == pytest.approx(1.0e-7)
    assert rendered[1, 2] == pytest.approx(1.0e-3)


def test_background_update_skips_current_complete_range(
    qtbot,
    monkeypatch,
):
    window = MainWindow()
    qtbot.addWidget(window)

    add_test_background_provider(window)

    provider_index = window.background_combo.findData(TEST_BACKGROUND_PROVIDER.id)
    window.background_combo.setCurrentIndex(provider_index)

    window.model_grid = make_grid()
    window.background_mosaic = make_background_mosaic()
    window._background_force_refresh = False

    monkeypatch.setattr(
        window,
        "_tile_range_for_current_viewport",
        lambda: window.background_mosaic.tile_range,
    )

    starts = []

    monkeypatch.setattr(
        window._background_thread_pool,
        "start",
        lambda worker: starts.append(worker),
    )

    window._update_background_for_viewport()

    assert starts == []


def test_stale_background_result_is_ignored(
    qtbot,
):
    window = MainWindow()
    qtbot.addWidget(window)

    add_test_background_provider(window)

    provider_index = window.background_combo.findData(TEST_BACKGROUND_PROVIDER.id)
    window.background_combo.setCurrentIndex(provider_index)

    window.model_grid = make_grid()
    original = make_background_mosaic()
    window.background_mosaic = original

    window._background_request_id = 10

    window._on_background_tiles_ready(
        9,
        original,
    )

    assert window.background_mosaic is original


def test_background_provider_change_preserves_viewport(
    qtbot,
    monkeypatch,
):
    window = MainWindow()
    qtbot.addWidget(window)

    add_test_background_provider(window)

    provider_index = window.background_combo.findData(TEST_BACKGROUND_PROVIDER.id)
    window.background_combo.setCurrentIndex(provider_index)

    window.model_grid = make_grid()
    window.background_mosaic = make_background_mosaic()

    viewport_before = window.canvas.current_viewport()

    refresh_calls = []

    monkeypatch.setattr(
        window,
        "refresh_view",
        lambda: refresh_calls.append(True),
    )

    scheduled = []

    monkeypatch.setattr(
        window,
        "_schedule_background_update",
        lambda viewport: scheduled.append(viewport),
    )

    window._on_background_changed(provider_index)

    assert window.canvas.current_viewport() == viewport_before
    assert refresh_calls == []
    assert len(scheduled) == 1


def test_background_provider_change_keeps_old_mosaic(
    qtbot,
):
    window = MainWindow()
    qtbot.addWidget(window)

    add_test_background_provider(window)

    old_mosaic = make_background_mosaic()

    window.background_mosaic = old_mosaic

    provider_index = window.background_combo.findData(TEST_BACKGROUND_PROVIDER.id)
    window.background_combo.setCurrentIndex(provider_index)

    assert window._active_background() is old_mosaic


def test_initial_background_selection_does_not_download_synchronously(
    qtbot,
    monkeypatch,
):
    window = MainWindow()
    qtbot.addWidget(window)

    add_test_background_provider(window)
    window.model_grid = make_grid()

    synchronous_calls = []

    monkeypatch.setattr(
        window,
        "_build_background_mosaic",
        lambda: synchronous_calls.append(True),
    )

    provider_index = window.background_combo.findData(TEST_BACKGROUND_PROVIDER.id)

    window.background_combo.setCurrentIndex(provider_index)

    assert synchronous_calls == []
    assert window._background_update_timer.isActive()


def test_background_update_starts_without_existing_mosaic(
    qtbot,
    monkeypatch,
):
    window = MainWindow()
    qtbot.addWidget(window)

    add_test_background_provider(window)
    window.model_grid = make_grid()

    provider_index = window.background_combo.findData(TEST_BACKGROUND_PROVIDER.id)

    blocked = window.background_combo.blockSignals(True)
    window.background_combo.setCurrentIndex(provider_index)
    window.background_combo.blockSignals(blocked)

    window.background_mosaic = None

    tile_range = make_background_mosaic().tile_range

    monkeypatch.setattr(
        window,
        "_tile_range_for_current_viewport",
        lambda: tile_range,
    )

    started = []

    monkeypatch.setattr(
        window._background_thread_pool,
        "start",
        lambda worker: started.append(worker),
    )

    window._update_background_for_viewport()

    assert len(started) == 1


def test_background_tiles_ready_applies_first_mosaic(
    qtbot,
    monkeypatch,
):
    window = MainWindow()
    qtbot.addWidget(window)

    add_test_background_provider(window)

    provider_index = window.background_combo.findData(TEST_BACKGROUND_PROVIDER.id)
    assert provider_index >= 0

    blocked = window.background_combo.blockSignals(True)
    window.background_combo.setCurrentIndex(provider_index)
    window.background_combo.blockSignals(blocked)

    window.model_grid = make_grid()
    window.background_mosaic = None

    mosaic = make_background_mosaic()

    window._background_request_id = 1

    applied = []

    monkeypatch.setattr(
        window.canvas,
        "replace_background_mosaic",
        lambda value: applied.append(value),
    )

    window._on_background_tiles_ready(
        1,
        mosaic,
    )

    assert applied == [mosaic]
    assert window.background_mosaic is mosaic


def test_fit_map_to_model_uses_grid_extent(
    qtbot,
    monkeypatch,
):
    window = MainWindow()
    qtbot.addWidget(window)

    window.model_grid = make_grid()

    none_index = window.background_combo.findData(BACKGROUND_NONE_KEY)

    blocked = window.background_combo.blockSignals(True)
    window.background_combo.setCurrentIndex(none_index)
    window.background_combo.blockSignals(blocked)

    fitted_extents = []

    monkeypatch.setattr(
        window.canvas,
        "fit_to_extent",
        lambda extent: fitted_extents.append(extent),
    )

    window.fit_map_to_model()

    assert fitted_extents == [window.model_grid.extent]


def test_fit_map_to_result_array(
    qtbot,
    monkeypatch,
):
    window = MainWindow()
    qtbot.addWidget(window)

    window.model_grid = None

    window.current_array = np.zeros((10, 20))

    fitted_extents = []

    monkeypatch.setattr(
        window.canvas,
        "fit_to_extent",
        lambda extent: fitted_extents.append(extent),
    )

    window.fit_map_to_model()

    assert fitted_extents == [
        (
            -0.5,
            19.5,
            9.5,
            -0.5,
        )
    ]


def test_set_window_boundaries_action_exists(
    qtbot,
):
    window = MainWindow()
    qtbot.addWidget(window)

    assert window.set_window_boundaries_action.text() == "Set Window Boundaries..."


def test_set_window_boundaries_applies_selected_extent(
    qtbot,
    monkeypatch,
):
    window = MainWindow()
    qtbot.addWidget(window)

    window.model_grid = make_grid()

    requested = MapViewState(
        xmin=100.0,
        xmax=200.0,
        ymin=300.0,
        ymax=400.0,
    )

    class FakeDialog:
        def __init__(
            self,
            **kwargs,
        ):
            self.selected_viewport = requested

        def exec(self):
            return QDialog.Accepted

    monkeypatch.setattr(
        "chikasui.gui.main_window.WindowBoundariesDialog",
        FakeDialog,
    )

    applied = []

    monkeypatch.setattr(
        window.canvas,
        "fit_to_boundaries",
        lambda viewport: applied.append(viewport),
    )

    window.set_window_boundaries()

    assert applied == [requested]


def test_select_window_action_exists(
    qtbot,
):
    window = MainWindow()
    qtbot.addWidget(window)

    assert window.select_window_action.text() == "Select Window by Rectangle"
    assert window.select_window_action.isCheckable()


def test_select_window_action_toggles_mode(
    qtbot,
):
    window = MainWindow()
    qtbot.addWidget(window)

    window.select_window_action.setChecked(True)
    window.toggle_window_selection(True)

    assert window.canvas._window_selection_active

    window.toggle_window_selection(False)

    assert not window.canvas._window_selection_active


def test_cancel_window_selection_action_starts_disabled(
    qtbot,
):
    window = MainWindow()
    qtbot.addWidget(window)

    assert not (window.cancel_window_selection_action.isEnabled())


def test_window_selection_enables_escape_action(
    qtbot,
):
    window = MainWindow()
    qtbot.addWidget(window)

    window.select_window_action.setChecked(True)
    window.toggle_window_selection(True)

    assert window.cancel_window_selection_action.isEnabled()


def test_escape_action_cancels_window_selection(
    qtbot,
):
    window = MainWindow()
    qtbot.addWidget(window)

    window.select_window_action.setChecked(True)
    window.toggle_window_selection(True)

    window.cancel_window_selection_action.trigger()

    assert not window.canvas._window_selection_active
    assert not window.select_window_action.isChecked()
    assert not window.cancel_window_selection_action.isEnabled()


def test_orientation_status_starts_with_2d_top(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)
    assert window.view_orientation_label.text() == "2D Top | Rotation: 0.0°"
    assert window.view_orientation_label in window.statusBar().children()


def test_orientation_status_survives_temporary_message(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)
    window.statusBar().showMessage("Temporary message", 1000)
    assert window.view_orientation_label.text() == "2D Top | Rotation: 0.0°"


def test_orientation_status_updates_from_canvas_signal(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)
    window.canvas._view_2d = View2DState(
        plane=ViewPlane.FRONT,
        rotation_degrees=30.0,
    )
    window.canvas.notify_view_orientation_changed()
    assert window.view_orientation_label.text() == "2D Front | Rotation: 30.0°"


def test_orientation_formatter_handles_side_and_negative_rotation():
    state = View2DState(plane=ViewPlane.SIDE, rotation_degrees=-15.25)
    assert format_view_orientation(state) == "2D Side | Rotation: -15.2°"


def test_rotate_view_action_exists(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)
    assert window.rotate_view_action.text() == "Rotate View..."
    assert window.reset_view_rotation_action.text() == "Reset View Orientation"


def test_rotate_view_numeric_input_applies_angle(qtbot, monkeypatch):
    window = MainWindow()
    qtbot.addWidget(window)
    monkeypatch.setattr(
        "chikasui.gui.main_window.QInputDialog.getDouble",
        lambda *args, **kwargs: (35.0, True),
    )
    applied = []
    monkeypatch.setattr(window.canvas, "set_view_rotation", applied.append)
    window.rotate_map_view()
    assert applied == [35.0]


def test_rotate_view_cancel_does_not_change_angle(qtbot, monkeypatch):
    window = MainWindow()
    qtbot.addWidget(window)
    monkeypatch.setattr(
        "chikasui.gui.main_window.QInputDialog.getDouble",
        lambda *args, **kwargs: (35.0, False),
    )
    applied = []
    monkeypatch.setattr(window.canvas, "set_view_rotation", applied.append)
    window.rotate_map_view()
    assert applied == []


def test_reset_view_rotation_uses_zero(qtbot, monkeypatch):
    window = MainWindow()
    qtbot.addWidget(window)
    applied = []
    monkeypatch.setattr(window.canvas, "set_view_rotation", applied.append)
    window.reset_map_view_rotation()
    assert applied == [0.0]
