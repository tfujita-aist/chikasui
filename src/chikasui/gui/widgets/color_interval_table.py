from __future__ import annotations

import csv
import io
import itertools
import math
from dataclasses import dataclass

from PySide6.QtCore import Signal
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QTableWidget,
    QTableWidgetItem,
)

from chikasui.visualization.colormaps import (
    AxisScale,
    ColorInterval,
    ColorScaleValidationError,
    normalize_color,
)

COLUMN_MINIMUM = 0
COLUMN_MINIMUM_COLOR = 1
COLUMN_MAXIMUM = 2
COLUMN_MAXIMUM_COLOR = 3

COLUMN_COUNT = 4

COLUMN_HEADERS = (
    "Minimum",
    "Minimum color",
    "Maximum",
    "Maximum color",
)

_HEADER_NAMES = {
    "minimum",
    "min",
    "minimum color",
    "min color",
    "maximum",
    "max",
    "maximum color",
    "max color",
}


class ColorIntervalTableError(ValueError):
    """Raised when color-interval table input is invalid."""


@dataclass(frozen=True)
class ParsedIntervalRow:
    """One parsed clipboard row before domain validation."""

    minimum: float
    minimum_color: str
    maximum: float
    maximum_color: str


def _parse_number(
    text: str,
    *,
    row_number: int,
    column_name: str,
) -> float:
    cleaned = text.strip()

    if not cleaned:
        raise ColorIntervalTableError(f"Row {row_number}: {column_name} must not be empty.")

    try:
        value = float(cleaned)
    except ValueError as exc:
        raise ColorIntervalTableError(
            f'Row {row_number}: invalid {column_name} value "{text}".'
        ) from exc

    if not math.isfinite(value):
        raise ColorIntervalTableError(f"Row {row_number}: {column_name} must be finite.")

    return value


def _is_header_row(
    cells: list[str],
) -> bool:
    normalized = {cell.strip().casefold() for cell in cells if cell.strip()}

    return bool(
        normalized
        and normalized.issubset(_HEADER_NAMES)
        and ("minimum" in normalized or "min" in normalized)
    )


def parse_interval_clipboard(
    text: str,
) -> list[ParsedIntervalRow]:
    """
    Parse tab-separated spreadsheet data.

    Expected columns:
    Minimum, Minimum color, Maximum, Maximum color.
    """
    if not text.strip():
        raise ColorIntervalTableError("Clipboard data is empty.")

    rows = list(
        csv.reader(
            io.StringIO(text),
            delimiter="\t",
        )
    )

    parsed: list[ParsedIntervalRow] = []

    for source_index, cells in enumerate(
        rows,
        start=1,
    ):
        if not cells or all(not cell.strip() for cell in cells):
            continue

        if not parsed and _is_header_row(cells):
            continue

        if len(cells) != COLUMN_COUNT:
            raise ColorIntervalTableError(
                f"Row {source_index}: expected "
                f"{COLUMN_COUNT} tab-separated "
                f"columns, found {len(cells)}."
            )

        minimum_text = cells[COLUMN_MINIMUM]
        minimum_color = cells[COLUMN_MINIMUM_COLOR].strip()
        maximum_text = cells[COLUMN_MAXIMUM]
        maximum_color = cells[COLUMN_MAXIMUM_COLOR].strip()

        minimum = _parse_number(
            minimum_text,
            row_number=source_index,
            column_name="Minimum",
        )
        maximum = _parse_number(
            maximum_text,
            row_number=source_index,
            column_name="Maximum",
        )

        try:
            normalized_minimum_color = normalize_color(minimum_color)
        except ColorScaleValidationError as exc:
            raise ColorIntervalTableError(
                f'Row {source_index}: invalid Minimum color "{minimum_color}".'
            ) from exc

        try:
            normalized_maximum_color = normalize_color(maximum_color)
        except ColorScaleValidationError as exc:
            raise ColorIntervalTableError(
                f'Row {source_index}: invalid Maximum color "{maximum_color}".'
            ) from exc

        parsed.append(
            ParsedIntervalRow(
                minimum=minimum,
                minimum_color=(normalized_minimum_color),
                maximum=maximum,
                maximum_color=(normalized_maximum_color),
            )
        )

    if not parsed:
        raise ColorIntervalTableError("Clipboard data contains no color intervals.")

    return sorted(
        parsed,
        key=lambda row: row.minimum,
    )


class ColorIntervalTable(QTableWidget):
    """Editable table for interval-based custom color scales."""

    intervals_changed = Signal()

    def __init__(
        self,
        parent=None,
    ) -> None:
        super().__init__(
            0,
            COLUMN_COUNT,
            parent,
        )

        self.setHorizontalHeaderLabels(COLUMN_HEADERS)
        self.setSelectionBehavior(QAbstractItemView.SelectItems)
        self.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.setAlternatingRowColors(True)

        horizontal_header = self.horizontalHeader()
        horizontal_header.setStretchLastSection(True)

        self.setColumnWidth(
            COLUMN_MINIMUM,
            130,
        )
        self.setColumnWidth(
            COLUMN_MINIMUM_COLOR,
            150,
        )
        self.setColumnWidth(
            COLUMN_MAXIMUM,
            130,
        )

        self.itemChanged.connect(self.intervals_changed)

    def set_intervals(
        self,
        intervals: (list[ColorInterval] | tuple[ColorInterval, ...]),
    ) -> None:
        """Replace all rows with the supplied intervals."""
        self.blockSignals(True)

        try:
            self.setRowCount(0)

            for interval in intervals:
                self._append_interval(interval)
        finally:
            self.blockSignals(False)

        self.intervals_changed.emit()

    def _append_interval(
        self,
        interval: ColorInterval,
    ) -> None:
        row = self.rowCount()
        self.insertRow(row)

        self.setItem(
            row,
            COLUMN_MINIMUM,
            QTableWidgetItem(_format_number(interval.minimum)),
        )
        self.setItem(
            row,
            COLUMN_MINIMUM_COLOR,
            QTableWidgetItem(normalize_color(interval.minimum_color)),
        )
        self.setItem(
            row,
            COLUMN_MAXIMUM,
            QTableWidgetItem(_format_number(interval.maximum)),
        )
        self.setItem(
            row,
            COLUMN_MAXIMUM_COLOR,
            QTableWidgetItem(normalize_color(interval.maximum_color)),
        )

    def add_interval(
        self,
        interval: ColorInterval,
    ) -> None:
        """Append one interval."""
        self.blockSignals(True)

        try:
            self._append_interval(interval)
        finally:
            self.blockSignals(False)

        self.intervals_changed.emit()

    def add_default_interval(
        self,
        axis_scale: AxisScale,
    ) -> None:
        """
        Add a default interval after the last row.

        Linear scales extend by the previous interval width.
        Logarithmic scales extend by the previous ratio.
        """
        existing = self.intervals(
            axis_scale=axis_scale,
        )

        if not existing:
            if axis_scale == AxisScale.LOGARITHMIC:
                interval = ColorInterval(
                    minimum=1.0,
                    minimum_color="#0000ff",
                    maximum=10.0,
                    maximum_color="#ff0000",
                )
            else:
                interval = ColorInterval(
                    minimum=0.0,
                    minimum_color="#0000ff",
                    maximum=1.0,
                    maximum_color="#ff0000",
                )

            self.add_interval(interval)
            return

        last = existing[-1]

        if axis_scale == AxisScale.LOGARITHMIC:
            ratio = last.maximum / last.minimum
            minimum = last.maximum
            maximum = minimum * ratio
        else:
            width = last.maximum - last.minimum
            minimum = last.maximum
            maximum = minimum + width

        interval = ColorInterval(
            minimum=minimum,
            minimum_color=(last.maximum_color),
            maximum=maximum,
            maximum_color=(last.maximum_color),
        )
        self.add_interval(interval)

    def remove_selected_rows(
        self,
    ) -> None:
        """Remove every selected table row."""
        selected_rows = sorted(
            {index.row() for index in (self.selectedIndexes())},
            reverse=True,
        )

        if not selected_rows:
            current_row = self.currentRow()

            if current_row >= 0:
                selected_rows = [current_row]

        if not selected_rows:
            return

        self.blockSignals(True)

        try:
            for row in selected_rows:
                self.removeRow(row)
        finally:
            self.blockSignals(False)

        self.intervals_changed.emit()

    def intervals(
        self,
        *,
        axis_scale: AxisScale,
    ) -> tuple[ColorInterval, ...]:
        """Read and validate the current table contents."""
        intervals: list[ColorInterval] = []

        for row in range(self.rowCount()):
            row_number = row + 1

            minimum_text = self._cell_text(
                row,
                COLUMN_MINIMUM,
            )
            minimum_color = self._cell_text(
                row,
                COLUMN_MINIMUM_COLOR,
            )
            maximum_text = self._cell_text(
                row,
                COLUMN_MAXIMUM,
            )
            maximum_color = self._cell_text(
                row,
                COLUMN_MAXIMUM_COLOR,
            )

            minimum = _parse_number(
                minimum_text,
                row_number=row_number,
                column_name="Minimum",
            )
            maximum = _parse_number(
                maximum_text,
                row_number=row_number,
                column_name="Maximum",
            )

            interval = ColorInterval(
                minimum=minimum,
                minimum_color=minimum_color,
                maximum=maximum,
                maximum_color=maximum_color,
            )

            try:
                interval.validate(axis_scale)
            except ColorScaleValidationError as exc:
                raise ColorIntervalTableError(f"Row {row_number}: {exc}") from exc

            intervals.append(interval)

        if not intervals:
            raise ColorIntervalTableError("At least one color interval is required.")

        intervals.sort(key=lambda interval: interval.minimum)

        for previous, current in itertools.pairwise(intervals):
            if not math.isclose(
                previous.maximum,
                current.minimum,
                rel_tol=1.0e-12,
                abs_tol=1.0e-15,
            ):
                if current.minimum < previous.maximum:
                    message = "intervals overlap."
                else:
                    message = "intervals are not contiguous."

                raise ColorIntervalTableError(f"Rows are invalid: {message}")

        return tuple(intervals)

    def paste_from_clipboard(
        self,
    ) -> None:
        """Replace table contents with clipboard rows."""
        clipboard = QApplication.clipboard()
        text = clipboard.text()

        parsed = parse_interval_clipboard(text)

        intervals = [
            ColorInterval(
                minimum=row.minimum,
                minimum_color=(row.minimum_color),
                maximum=row.maximum,
                maximum_color=(row.maximum_color),
            )
            for row in parsed
        ]
        self.set_intervals(intervals)

    def keyPressEvent(self, event) -> None:
        if event.matches(QKeySequence.Paste):
            try:
                self.paste_from_clipboard()
            except ColorIntervalTableError:
                # The manager dialog validates and reports
                # paste errors through its explicit Paste
                # button. Keyboard paste leaves the current
                # table unchanged when input is invalid.
                pass

            return

        super().keyPressEvent(event)

    def _cell_text(
        self,
        row: int,
        column: int,
    ) -> str:
        item = self.item(
            row,
            column,
        )

        if item is None:
            return ""

        return item.text().strip()


def _format_number(
    value: float,
) -> str:
    return f"{value:.15g}"
