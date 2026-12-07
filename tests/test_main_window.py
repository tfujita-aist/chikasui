import sys
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QProcess

from chikasui.gui.main_window import MainWindow
from chikasui.readers.modpath import (
    EndpointResult,
    PathlineResult,
)


def test_invalid_manual_range_is_restored(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)

    window.auto_range_check.setChecked(False)

    window._color_scale.minimum = 0.0
    window._color_scale.maximum = 1.0

    window.minimum_spin.setValue(0.8)
    window.maximum_spin.setValue(0.5)

    window._commit_color_range()

    assert window.minimum_spin.value() == pytest.approx(0.0)
    assert window.maximum_spin.value() == pytest.approx(1.0)


def test_invalid_log_scale_toggle_is_restored(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)

    window.auto_range_check.setChecked(False)

    window._color_scale.minimum = 0.0
    window._color_scale.maximum = 1.0
    window._color_scale.logarithmic = False

    window.minimum_spin.setValue(0.0)
    window.maximum_spin.setValue(1.0)

    window.log_check.setChecked(True)

    assert not window.log_check.isChecked()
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
