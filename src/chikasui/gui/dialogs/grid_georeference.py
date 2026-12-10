from __future__ import annotations

import math

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from chikasui.core.models import GridDefinition
from chikasui.readers.georeference import (
    GeoreferenceLoadError,
    load_visual_modflow_georeference,
)
from chikasui.spatial.transform import (
    crs_display_name,
)


class GridGeoreferenceDialog(QDialog):
    """Edit the spatial reference of a structured model grid."""

    grid_applied = Signal(object)

    def __init__(
        self,
        *,
        grid: GridDefinition,
        original_grid: GridDefinition,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)

        self.setWindowTitle("Georeference Model Grid")
        self.resize(680, 390)
        self.setMinimumWidth(620)

        self.grid = grid
        self.original_grid = original_grid
        self._loaded_crs_definition: str | None = None

        self._build_ui()
        self._load_grid_values(self.grid)
        self._update_extent_preview()

    def _build_ui(self) -> None:
        root_layout = QVBoxLayout(self)

        explanation = QLabel(
            "Set the coordinate reference system, lower-left "
            "grid origin, and counter-clockwise rotation angle. "
            "The original MODFLOW files are not modified."
        )
        explanation.setWordWrap(True)
        root_layout.addWidget(explanation)

        form = QFormLayout()

        self.crs_edit = QLineEdit()
        self.crs_edit.setPlaceholderText("Example: EPSG:6677")

        self.xorigin_edit = QLineEdit()
        self.yorigin_edit = QLineEdit()
        self.rotation_edit = QLineEdit()

        self.xorigin_edit.setPlaceholderText("Example: 50000.0")
        self.yorigin_edit.setPlaceholderText("Example: 25000.0")
        self.rotation_edit.setPlaceholderText("Degrees counter-clockwise")

        form.addRow(
            "CRS",
            self.crs_edit,
        )
        form.addRow(
            "X origin",
            self.xorigin_edit,
        )
        form.addRow(
            "Y origin",
            self.yorigin_edit,
        )
        form.addRow(
            "Rotation",
            self.rotation_edit,
        )

        root_layout.addLayout(form)

        self.current_extent_edit = QLineEdit()
        self.proposed_extent_edit = QLineEdit()

        for extent_edit in (
            self.current_extent_edit,
            self.proposed_extent_edit,
        ):
            extent_edit.setReadOnly(True)
            extent_edit.setMinimumWidth(420)
            extent_edit.setCursorPosition(0)

        extent_form = QFormLayout()
        extent_form.addRow(
            "Current extent",
            self.current_extent_edit,
        )
        extent_form.addRow(
            "Proposed extent",
            self.proposed_extent_edit,
        )

        root_layout.addLayout(extent_form)

        control_row = QHBoxLayout()

        self.load_mfw_button = QPushButton("Load MFW...")
        self.reset_button = QPushButton("Reset from Model")
        self.preview_button = QPushButton("Update Preview")

        control_row.addWidget(self.load_mfw_button)
        control_row.addWidget(self.reset_button)
        control_row.addWidget(self.preview_button)
        control_row.addStretch(1)

        root_layout.addLayout(control_row)

        self.button_box = QDialogButtonBox(QDialogButtonBox.Apply | QDialogButtonBox.Close)
        root_layout.addWidget(self.button_box)

        self.load_mfw_button.clicked.connect(self.load_mfw)
        self.reset_button.clicked.connect(self.reset_from_model)
        self.preview_button.clicked.connect(self._update_extent_preview)
        self.button_box.button(QDialogButtonBox.Apply).clicked.connect(self.apply_changes)
        self.button_box.rejected.connect(self.reject)

    def _load_grid_values(
        self,
        grid: GridDefinition,
    ) -> None:
        self._loaded_crs_definition = grid.crs

        if grid.crs is None:
            self.crs_edit.clear()
            self.crs_edit.setToolTip("")
        else:
            self.crs_edit.setText(crs_display_name(grid.crs))
            self.crs_edit.setToolTip(grid.crs)

        self.crs_edit.setModified(False)
        self.crs_edit.setCursorPosition(0)

        self.xorigin_edit.setText(_format_number(grid.xorigin))
        self.yorigin_edit.setText(_format_number(grid.yorigin))
        self.rotation_edit.setText(_format_number(grid.angrot))

    def _read_float(
        self,
        edit: QLineEdit,
        *,
        field_name: str,
    ) -> float:
        """Read one finite floating-point value from a line edit."""
        text = edit.text().strip()

        if not text:
            raise ValueError(f"{field_name} must not be empty.")

        try:
            value = float(text)
        except ValueError as exc:
            raise ValueError(f"{field_name} must be a number.") from exc

        if not math.isfinite(value):
            raise ValueError(f"{field_name} must be finite.")

        return value

    def proposed_grid(
        self,
    ) -> GridDefinition:
        """Return a grid based on the current form values."""
        xorigin = self._read_float(
            self.xorigin_edit,
            field_name="X origin",
        )
        yorigin = self._read_float(
            self.yorigin_edit,
            field_name="Y origin",
        )
        rotation = self._read_float(
            self.rotation_edit,
            field_name="Rotation",
        )

        crs_text = self.crs_edit.text().strip()

        if not crs_text:
            crs = None
        elif (
            not self.crs_edit.isModified()
            and self._loaded_crs_definition is not None
            and crs_text == crs_display_name(self._loaded_crs_definition)
        ):
            crs = self._loaded_crs_definition
        else:
            crs = crs_text

        return self.grid.with_spatial_reference(
            xorigin=xorigin,
            yorigin=yorigin,
            angrot=rotation,
            crs=crs,
        )

    def _update_extent_preview(
        self,
    ) -> None:
        self.current_extent_edit.setText(_format_extent(self.grid.extent))
        self.current_extent_edit.setCursorPosition(0)

        try:
            proposed = self.proposed_grid()
        except ValueError as exc:
            self.proposed_extent_edit.setText(str(exc))
            self.proposed_extent_edit.setCursorPosition(0)
            return

        self.proposed_extent_edit.setText(_format_extent(proposed.extent))
        self.proposed_extent_edit.setCursorPosition(0)

    def apply_changes(self) -> None:
        """Validate, apply, and emit the edited grid."""
        try:
            updated = self.proposed_grid()
        except ValueError as exc:
            QMessageBox.warning(
                self,
                "Invalid georeference",
                str(exc),
            )
            return

        self.grid = updated
        self._loaded_crs_definition = updated.crs
        self.crs_edit.setModified(False)
        self._update_extent_preview()
        self.grid_applied.emit(updated)

    def load_mfw(self) -> None:
        """Load spatial-reference values from MFW and PRJ files."""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Visual MODFLOW georeference",
            "",
            ("Visual MODFLOW workspace files (*.mfw *.MFW);;All files (*)"),
        )

        if not path:
            return

        try:
            georeference = load_visual_modflow_georeference(path)
        except GeoreferenceLoadError as exc:
            QMessageBox.warning(
                self,
                "Could not load georeference",
                str(exc),
            )
            return

        self._loaded_crs_definition = georeference.crs
        self.crs_edit.setText(georeference.crs_display_name)
        self.crs_edit.setToolTip(georeference.crs or "")
        self.crs_edit.setModified(False)
        self.crs_edit.setCursorPosition(0)
        converted_grid = georeference.apply_to_grid(self.grid)

        self.xorigin_edit.setText(_format_number(converted_grid.xorigin))
        self.yorigin_edit.setText(_format_number(converted_grid.yorigin))
        self.rotation_edit.setText(_format_number(converted_grid.angrot))

        self._update_extent_preview()

    def reset_from_model(self) -> None:
        """Restore spatial values originally loaded from the model."""
        self._load_grid_values(self.original_grid)
        self._update_extent_preview()


def _format_number(
    value: float,
) -> str:
    return f"{value:.15g}"


def _format_extent(
    extent: tuple[
        float,
        float,
        float,
        float,
    ],
) -> str:
    xmin, xmax, ymin, ymax = extent

    return (
        f"X [{_format_number(xmin)}, "
        f"{_format_number(xmax)}]   "
        f"Y [{_format_number(ymin)}, "
        f"{_format_number(ymax)}]"
    )
