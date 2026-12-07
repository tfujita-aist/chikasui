from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ColorScaleSettings:
    """Committed settings currently used by the map renderer."""

    minimum: float = 0.0
    maximum: float = 1.0
    tick_interval: float = 0.1
    logarithmic: bool = False

    def validate_range(self) -> None:
        if self.maximum <= self.minimum:
            raise ValueError("Maximum must be greater than Minimum.")

        if self.logarithmic and self.minimum <= 0.0:
            raise ValueError("Logarithmic scale requires Minimum to be greater than zero.")

    def validate_tick_interval(self) -> None:
        if self.tick_interval <= 0.0:
            raise ValueError("Tick interval must be greater than zero.")
