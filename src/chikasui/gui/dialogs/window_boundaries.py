from __future__ import annotations

from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QMessageBox,
    QVBoxLayout,
)

from chikasui.gui.map_canvas import MapViewState


class WindowBoundariesDialog(QDialog):
    """Edit the visible map boundaries."""

    def __init__(
        self,
        *,
        viewport: MapViewState,
        crs_name: str,
        parent=None,
    ) -> None:
        super().__init__(parent)

        self.setWindowTitle("Set Window Boundaries")
        self.setMinimumWidth(420)

        layout = QVBoxLayout(self)
        form = QFormLayout()

        self.minimum_x_spin = self._create_spinbox()
        self.maximum_x_spin = self._create_spinbox()
        self.minimum_y_spin = self._create_spinbox()
        self.maximum_y_spin = self._create_spinbox()

        self.minimum_x_spin.setValue(min(viewport.xmin, viewport.xmax))
        self.maximum_x_spin.setValue(max(viewport.xmin, viewport.xmax))
        self.minimum_y_spin.setValue(min(viewport.ymin, viewport.ymax))
        self.maximum_y_spin.setValue(max(viewport.ymin, viewport.ymax))

        form.addRow(
            "Minimum X",
            self.minimum_x_spin,
        )
        form.addRow(
            "Maximum X",
            self.maximum_x_spin,
        )
        form.addRow(
            "Minimum Y",
            self.minimum_y_spin,
        )
        form.addRow(
            "Maximum Y",
            self.maximum_y_spin,
        )
        form.addRow(
            "Coordinate system",
            QLabel(crs_name),
        )

        layout.addLayout(form)

        buttons = QDialogButtonBox(QDialogButtonBox.Apply | QDialogButtonBox.Cancel)

        buttons.button(QDialogButtonBox.Apply).clicked.connect(self._apply)
        buttons.rejected.connect(self.reject)

        layout.addWidget(buttons)

        self.selected_viewport: MapViewState | None = None

    @staticmethod
    def _create_spinbox() -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setDecimals(8)
        spin.setRange(
            -1.0e15,
            1.0e15,
        )
        spin.setSingleStep(100.0)
        spin.setKeyboardTracking(False)
        return spin

    def _apply(self) -> None:
        """Validate and accept the requested boundaries."""
        xmin = self.minimum_x_spin.value()
        xmax = self.maximum_x_spin.value()
        ymin = self.minimum_y_spin.value()
        ymax = self.maximum_y_spin.value()

        if xmax <= xmin or ymax <= ymin:
            QMessageBox.warning(
                self,
                "Invalid boundaries",
                "Maximum X and Maximum Y must be greater than their minimum values.",
            )
            return

        self.selected_viewport = MapViewState(
            xmin=xmin,
            xmax=xmax,
            ymin=ymin,
            ymax=ymax,
        )
        self.accept()
