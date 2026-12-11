from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from chikasui.results.summary import (
    ArrayStatistics,
    ResultFileSummary,
)


class ResultSummaryDialog(QDialog):
    """Display result metadata and descriptive statistics."""

    def __init__(
        self,
        *,
        parent=None,
        file_path: str,
        kind: str,
        label: str,
        precision: str | None,
        shape: tuple[int, ...] | None,
        file_summary: ResultFileSummary,
        current_statistics: ArrayStatistics,
        current_time: float | None,
        current_layer: int,
    ) -> None:
        super().__init__(parent)

        self.setWindowTitle("Result Summary")
        self.resize(
            620,
            500,
        )

        layout = QVBoxLayout(self)

        tabs = QTabWidget()
        tabs.addTab(
            _build_file_page(
                file_path=file_path,
                kind=kind,
                label=label,
                precision=precision,
                shape=shape,
                summary=file_summary,
            ),
            "File",
        )
        tabs.addTab(
            _build_current_page(
                statistics=(current_statistics),
                time=current_time,
                layer=current_layer,
            ),
            "Current View",
        )

        layout.addWidget(tabs)

        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        buttons.clicked.connect(self.accept)
        layout.addWidget(buttons)


def _build_file_page(
    *,
    file_path: str,
    kind: str,
    label: str,
    precision: str | None,
    shape: tuple[int, ...] | None,
    summary: ResultFileSummary,
) -> QWidget:
    page = QWidget()
    form = QFormLayout(page)

    path_label = QLabel(file_path)
    path_label.setWordWrap(True)
    path_label.setTextInteractionFlags(Qt.TextSelectableByMouse)

    form.addRow(
        "File",
        path_label,
    )
    form.addRow(
        "Kind",
        QLabel(kind),
    )
    form.addRow(
        "Label",
        QLabel(label),
    )
    form.addRow(
        "Precision",
        QLabel(precision or "Unknown"),
    )
    form.addRow(
        "Shape",
        QLabel(_format_shape(shape)),
    )
    form.addRow(
        "Times",
        QLabel(f"{summary.time_count:,}"),
    )
    form.addRow(
        "First time",
        QLabel(_format_optional_number(summary.first_time)),
    )
    form.addRow(
        "Last time",
        QLabel(_format_optional_number(summary.last_time)),
    )

    _add_statistics_rows(
        form,
        summary.statistics,
    )

    return page


def _build_current_page(
    *,
    statistics: ArrayStatistics,
    time: float | None,
    layer: int,
) -> QWidget:
    page = QWidget()
    form = QFormLayout(page)

    form.addRow(
        "Time",
        QLabel(_format_optional_number(time)),
    )
    form.addRow(
        "Layer",
        QLabel(str(layer)),
    )

    _add_statistics_rows(
        form,
        statistics,
    )

    return page


def _add_statistics_rows(
    form: QFormLayout,
    statistics: ArrayStatistics,
) -> None:
    form.addRow(
        "Total values",
        QLabel(f"{statistics.total_count:,}"),
    )
    form.addRow(
        "Valid values",
        QLabel(f"{statistics.valid_count:,}"),
    )
    form.addRow(
        "No-data values",
        QLabel(f"{statistics.no_data_count:,}"),
    )
    form.addRow(
        "Minimum",
        QLabel(_format_optional_number(statistics.minimum)),
    )
    form.addRow(
        "Maximum",
        QLabel(_format_optional_number(statistics.maximum)),
    )
    form.addRow(
        "Mean",
        QLabel(_format_optional_number(statistics.mean)),
    )
    form.addRow(
        "Median",
        QLabel(_format_optional_number(statistics.median)),
    )
    form.addRow(
        "Standard deviation",
        QLabel(_format_optional_number(statistics.standard_deviation)),
    )


def _format_optional_number(
    value: float | None,
) -> str:
    if value is None:
        return "—"

    return f"{value:.10g}"


def _format_shape(
    shape: tuple[int, ...] | None,
) -> str:
    if shape is None:
        return "Unknown"

    return " × ".join(str(value) for value in shape)
