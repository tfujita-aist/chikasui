from __future__ import annotations

import math

from PySide6.QtGui import QValidator
from PySide6.QtWidgets import QDoubleSpinBox


class ScientificDoubleSpinBox(QDoubleSpinBox):
    """Double spin box that displays and accepts scientific notation."""

    def __init__(self, parent=None):
        super().__init__(parent)

        self.setDecimals(15)
        self.setRange(-1.0e300, 1.0e300)
        self.setKeyboardTracking(False)

    def textFromValue(self, value: float) -> str:
        if value == 0.0:
            return "0"

        absolute = abs(value)

        if 1.0e-4 <= absolute < 1.0e6:
            return f"{value:.12g}"

        return f"{value:.12e}"

    def valueFromText(self, text: str) -> float:
        cleaned = text.strip().replace(",", "")

        try:
            return float(cleaned)
        except ValueError:
            return self.value()

    def validate(
        self,
        text: str,
        position: int,
    ) -> tuple[QValidator.State, str, int]:
        cleaned = text.strip()

        if cleaned in {
            "",
            "+",
            "-",
            ".",
            "+.",
            "-.",
        }:
            return (
                QValidator.State.Intermediate,
                text,
                position,
            )

        try:
            value = float(cleaned)
        except ValueError:
            # Partial exponent inputs such as "1e" or "1e-"
            # remain editable.
            lowered = cleaned.lower()

            if lowered.endswith(("e", "e+", "e-")):
                return (
                    QValidator.State.Intermediate,
                    text,
                    position,
                )

            return (
                QValidator.State.Invalid,
                text,
                position,
            )

        if not math.isfinite(value):
            return (
                QValidator.State.Invalid,
                text,
                position,
            )

        return (
            QValidator.State.Acceptable,
            text,
            position,
        )
