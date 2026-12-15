"""Numeric camera orientation editor for the 3D view."""

from PySide6.QtWidgets import QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QVBoxLayout

from chikasui.visualization.camera_orientation import CameraAngles


class CameraOrientationDialog(QDialog):
    def __init__(self, angles: CameraAngles, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("3D Camera Orientation")
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.azimuth_spin = self._spin(0.0, 360.0, angles.azimuth)
        self.elevation_spin = self._spin(-90.0, 90.0, angles.elevation)
        self.roll_spin = self._spin(-180.0, 180.0, angles.roll)
        form.addRow("Azimuth (degrees)", self.azimuth_spin)
        form.addRow("Elevation (degrees)", self.elevation_spin)
        form.addRow("Roll (degrees)", self.roll_spin)
        layout.addLayout(form)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.setMinimumWidth(360)

    @staticmethod
    def _spin(minimum: float, maximum: float, value: float) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(minimum, maximum)
        spin.setDecimals(2)
        spin.setSingleStep(5.0)
        spin.setValue(value)
        return spin

    def angles(self) -> CameraAngles:
        return CameraAngles(
            self.azimuth_spin.value(),
            self.elevation_spin.value(),
            self.roll_spin.value(),
        )
