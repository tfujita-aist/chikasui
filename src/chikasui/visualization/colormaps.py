from __future__ import annotations

import math
import re
from dataclasses import dataclass
from enum import StrEnum
from uuid import UUID, uuid4

import numpy as np
from matplotlib.colors import (
    LinearSegmentedColormap,
    is_color_like,
    to_hex,
    to_rgba,
)

_RGB_FUNCTION_PATTERN = re.compile(
    r"""
    ^\s*
    rgb
    \s*\(
    \s*(\d{1,3})
    \s*,\s*
    (\d{1,3})
    \s*,\s*
    (\d{1,3})
    \s*\)
    \s*$
    """,
    re.IGNORECASE | re.VERBOSE,
)

_RGB_CSV_PATTERN = re.compile(
    r"""
    ^\s*
    (\d{1,3})
    \s*,\s*
    (\d{1,3})
    \s*,\s*
    (\d{1,3})
    \s*$
    """,
    re.VERBOSE,
)


class ColorScaleValidationError(ValueError):
    """Raised when a custom color scale is invalid."""


class AxisScale(StrEnum):
    """Value-axis transformation used by a color scale."""

    LINEAR = "linear"
    LOGARITHMIC = "logarithmic"


class RangeStyleMode(StrEnum):
    """How values outside the scale range are displayed."""

    ENDPOINT = "endpoint"
    COLOR = "color"
    TRANSPARENT = "transparent"


@dataclass(frozen=True)
class RangeStyle:
    """Display style for values outside a custom scale range."""

    mode: RangeStyleMode = RangeStyleMode.ENDPOINT
    color: str | None = None

    def validate(self) -> None:
        """Validate the range style."""
        if self.mode == RangeStyleMode.COLOR:
            if self.color is None:
                raise ColorScaleValidationError("A color range style requires a color.")

            parse_color(self.color)
            return

        if self.color is not None:
            raise ColorScaleValidationError(
                "Endpoint and transparent range styles must not define a color."
            )

    def normalized(self) -> RangeStyle:
        """Return a normalized copy of the range style."""
        self.validate()

        if self.mode == RangeStyleMode.COLOR:
            return RangeStyle(
                mode=self.mode,
                color=normalize_color(self.color or ""),
            )

        return RangeStyle(
            mode=self.mode,
            color=None,
        )

    @classmethod
    def endpoint(cls) -> RangeStyle:
        """Return the default endpoint-color style."""
        return cls(mode=RangeStyleMode.ENDPOINT)

    @classmethod
    def transparent(cls) -> RangeStyle:
        """Return a transparent range style."""
        return cls(mode=RangeStyleMode.TRANSPARENT)

    @classmethod
    def specified_color(
        cls,
        color: str,
    ) -> RangeStyle:
        """Return a specified-color range style."""
        return cls(
            mode=RangeStyleMode.COLOR,
            color=color,
        ).normalized()


def parse_color(
    value: str,
) -> tuple[float, float, float, float]:
    """Parse a named, hexadecimal, or decimal RGB color."""
    text = value.strip()

    if not text:
        raise ColorScaleValidationError("Color must not be empty.")

    match = _RGB_FUNCTION_PATTERN.fullmatch(text)

    if match is None:
        match = _RGB_CSV_PATTERN.fullmatch(text)

    if match is not None:
        red, green, blue = (int(component) for component in match.groups())

        components = (red, green, blue)

        if any(component < 0 or component > 255 for component in components):
            raise ColorScaleValidationError("RGB components must be between 0 and 255.")

        return (
            red / 255.0,
            green / 255.0,
            blue / 255.0,
            1.0,
        )

    if not is_color_like(text):
        raise ColorScaleValidationError(f"Unsupported color value: {value}")

    return to_rgba(text)


def normalize_color(
    value: str,
) -> str:
    """Return a normalized hexadecimal RGB color."""
    return to_hex(
        parse_color(value),
        keep_alpha=False,
    )


@dataclass(frozen=True)
class ColorInterval:
    """One absolute-value interval in a custom color scale."""

    minimum: float
    minimum_color: str
    maximum: float
    maximum_color: str

    def validate(
        self,
        axis_scale: AxisScale,
    ) -> None:
        """Validate interval limits and colors."""
        if not math.isfinite(self.minimum):
            raise ColorScaleValidationError("Interval minimum must be finite.")

        if not math.isfinite(self.maximum):
            raise ColorScaleValidationError("Interval maximum must be finite.")

        if self.maximum <= self.minimum:
            raise ColorScaleValidationError(
                "Interval maximum must be greater than interval minimum."
            )

        if axis_scale == AxisScale.LOGARITHMIC and self.minimum <= 0.0:
            raise ColorScaleValidationError(
                "Logarithmic interval values must be greater than zero."
            )

        parse_color(self.minimum_color)
        parse_color(self.maximum_color)

    def normalized_minimum_color(self) -> str:
        """Return the normalized lower-bound color."""
        return normalize_color(self.minimum_color)

    def normalized_maximum_color(self) -> str:
        """Return the normalized upper-bound color."""
        return normalize_color(self.maximum_color)

    @property
    def is_solid(self) -> bool:
        """Return whether the interval uses a single color."""
        return self.normalized_minimum_color() == self.normalized_maximum_color()


@dataclass(frozen=True)
class CustomColorScale:
    """Named interval-based custom color scale."""

    id: str
    name: str
    axis_scale: AxisScale
    intervals: tuple[ColorInterval, ...]
    under_style: RangeStyle = RangeStyle()
    over_style: RangeStyle = RangeStyle()

    @classmethod
    def create(
        cls,
        *,
        name: str,
        axis_scale: AxisScale,
        intervals: (list[ColorInterval] | tuple[ColorInterval, ...]),
        under_style: RangeStyle | None = None,
        over_style: RangeStyle | None = None,
    ) -> CustomColorScale:
        """Create a normalized custom scale with a new UUID."""
        normalized_intervals = tuple(
            ColorInterval(
                minimum=interval.minimum,
                minimum_color=normalize_color(interval.minimum_color),
                maximum=interval.maximum,
                maximum_color=normalize_color(interval.maximum_color),
            )
            for interval in intervals
        )

        scale = cls(
            id=str(uuid4()),
            name=name.strip(),
            axis_scale=axis_scale,
            intervals=normalized_intervals,
            under_style=(under_style or RangeStyle.endpoint()).normalized(),
            over_style=(over_style or RangeStyle.endpoint()).normalized(),
        )
        scale.validate()

        return scale

    def validate(self) -> None:
        """Validate identity, intervals, and continuity."""
        if not self.name.strip():
            raise ColorScaleValidationError("Color-scale name must not be empty.")

        try:
            UUID(self.id)
        except ValueError as exc:
            raise ColorScaleValidationError("Color-scale ID must be a valid UUID.") from exc

        self.under_style.validate()
        self.over_style.validate()

        if not self.intervals:
            raise ColorScaleValidationError("A custom color scale requires at least one interval.")

        previous: ColorInterval | None = None

        for interval in self.intervals:
            interval.validate(self.axis_scale)

            if previous is not None:
                boundaries_match = math.isclose(
                    previous.maximum,
                    interval.minimum,
                    rel_tol=1.0e-12,
                    abs_tol=1.0e-15,
                )

                if interval.minimum < previous.maximum and not boundaries_match:
                    raise ColorScaleValidationError("Color intervals must not overlap.")

                if not boundaries_match:
                    raise ColorScaleValidationError("Color intervals must be contiguous.")

            previous = interval

    @property
    def minimum(self) -> float:
        """Return the scale minimum."""
        self.validate()
        return self.intervals[0].minimum

    @property
    def maximum(self) -> float:
        """Return the scale maximum."""
        self.validate()
        return self.intervals[-1].maximum

    @property
    def colorbar_extend(self) -> str:
        """Return the Matplotlib colorbar extension mode."""
        show_under = self.under_style.mode != RangeStyleMode.TRANSPARENT
        show_over = self.over_style.mode != RangeStyleMode.TRANSPARENT

        if show_under and show_over:
            return "both"

        if show_under:
            return "min"

        if show_over:
            return "max"

        return "neither"

    def transform_value(
        self,
        value: float,
    ) -> float:
        """Transform and normalize a value to the range 0 to 1."""
        self.validate()

        if not math.isfinite(value):
            raise ColorScaleValidationError("Color-scale values must be finite.")

        if self.axis_scale == AxisScale.LOGARITHMIC and value <= 0.0:
            raise ColorScaleValidationError(
                "Logarithmic color-scale values must be greater than zero."
            )

        if self.axis_scale == AxisScale.LINEAR:
            transformed_minimum = self.minimum
            transformed_maximum = self.maximum
            transformed_value = value
        else:
            transformed_minimum = math.log10(self.minimum)
            transformed_maximum = math.log10(self.maximum)
            transformed_value = math.log10(value)

        return (transformed_value - transformed_minimum) / (
            transformed_maximum - transformed_minimum
        )

    def normalized_intervals(
        self,
    ) -> tuple[
        tuple[float, str, float, str],
        ...,
    ]:
        """
        Return interval positions normalized to 0 to 1.

        Each result is:
        minimum position,
        minimum color,
        maximum position,
        maximum color.
        """
        self.validate()

        return tuple(
            (
                self.transform_value(interval.minimum),
                interval.normalized_minimum_color(),
                self.transform_value(interval.maximum),
                interval.normalized_maximum_color(),
            )
            for interval in self.intervals
        )

    def _segment_channel(
        self,
        channel_index: int,
        *,
        reverse: bool,
    ) -> list[tuple[float, float, float]]:
        """
        Build Matplotlib segment data for one RGB channel.

        The second tuple value is the color immediately below
        the position. The third tuple value is the color at and
        immediately above the position. This permits an abrupt
        color change at an interval boundary.
        """
        normalized = self.normalized_intervals()

        interval_colors: list[
            tuple[
                float,
                tuple[float, float, float, float],
                float,
                tuple[float, float, float, float],
            ]
        ] = []

        all_color_pairs = [
            (
                parse_color(minimum_color),
                parse_color(maximum_color),
            )
            for (
                _,
                minimum_color,
                _,
                maximum_color,
            ) in normalized
        ]

        if reverse:
            flattened_colors = [color for pair in all_color_pairs for color in pair]
            reversed_colors = list(reversed(flattened_colors))

            color_pairs = [
                (
                    reversed_colors[index],
                    reversed_colors[index + 1],
                )
                for index in range(
                    0,
                    len(reversed_colors),
                    2,
                )
            ]
        else:
            color_pairs = all_color_pairs

        for (
            normalized_interval,
            color_pair,
        ) in zip(
            normalized,
            color_pairs,
            strict=True,
        ):
            (
                minimum_position,
                _,
                maximum_position,
                _,
            ) = normalized_interval
            minimum_rgba, maximum_rgba = color_pair

            interval_colors.append(
                (
                    minimum_position,
                    minimum_rgba,
                    maximum_position,
                    maximum_rgba,
                )
            )

        first = interval_colors[0]
        segment: list[tuple[float, float, float]] = [
            (
                first[0],
                first[1][channel_index],
                first[1][channel_index],
            )
        ]

        for index, interval in enumerate(interval_colors):
            (
                _,
                _,
                maximum_position,
                maximum_rgba,
            ) = interval

            if index + 1 < len(interval_colors):
                next_minimum_rgba = interval_colors[index + 1][1]

                segment.append(
                    (
                        maximum_position,
                        maximum_rgba[channel_index],
                        next_minimum_rgba[channel_index],
                    )
                )
            else:
                segment.append(
                    (
                        maximum_position,
                        maximum_rgba[channel_index],
                        maximum_rgba[channel_index],
                    )
                )

        return segment

    @staticmethod
    def _range_style_color(
        colormap: LinearSegmentedColormap,
        style: RangeStyle,
        *,
        endpoint_position: float,
    ) -> tuple[float, float, float, float]:
        """Return one Matplotlib RGBA color for a range style."""
        style.validate()

        if style.mode == RangeStyleMode.ENDPOINT:
            red, green, blue, alpha = colormap(endpoint_position)

            return (
                float(red),
                float(green),
                float(blue),
                float(alpha),
            )

        if style.mode == RangeStyleMode.COLOR:
            red, green, blue, alpha = parse_color(style.color or "")

            return (
                float(red),
                float(green),
                float(blue),
                float(alpha),
            )

        return (
            0.0,
            0.0,
            0.0,
            0.0,
        )

    def to_colormap(
        self,
        *,
        samples: int = 256,
        reverse: bool = False,
    ) -> LinearSegmentedColormap:
        """
        Create a Matplotlib colormap.

        Equal colors at both interval ends produce a solid
        block. Different colors produce a linear gradient.
        Different colors on opposite sides of a shared boundary
        produce an abrupt color transition.
        """
        self.validate()

        if samples < 2:
            raise ValueError("Colormap samples must be at least 2.")

        segment_data = {
            "red": self._segment_channel(
                0,
                reverse=reverse,
            ),
            "green": self._segment_channel(
                1,
                reverse=reverse,
            ),
            "blue": self._segment_channel(
                2,
                reverse=reverse,
            ),
        }

        colormap = LinearSegmentedColormap(
            name=f"chikasui-{self.id}",
            segmentdata=segment_data,
            N=samples,
        )

        under_color = self._range_style_color(
            colormap,
            self.under_style,
            endpoint_position=0.0,
        )
        over_color = self._range_style_color(
            colormap,
            self.over_style,
            endpoint_position=1.0,
        )

        return colormap.with_extremes(
            under=under_color,
            over=over_color,
        )

    def duplicate(
        self,
        *,
        name: str,
    ) -> CustomColorScale:
        """Copy the scale using a new UUID and name."""
        duplicate = CustomColorScale.create(
            name=name,
            axis_scale=self.axis_scale,
            intervals=self.intervals,
            under_style=self.under_style,
            over_style=self.over_style,
        )
        duplicate.validate()
        return duplicate

    def internal_boundaries(
        self,
    ) -> tuple[float, ...]:
        """Return boundaries between adjacent intervals."""
        self.validate()

        return tuple(interval.maximum for interval in self.intervals[:-1])

    def colors_at(
        self,
        values: np.ndarray,
        *,
        reverse: bool = False,
    ) -> np.ndarray:
        """Return RGBA colors for absolute input values."""
        self.validate()

        numeric_values = np.asarray(
            values,
            dtype=float,
        )

        if self.axis_scale == AxisScale.LOGARITHMIC and np.any(numeric_values <= 0.0):
            raise ColorScaleValidationError(
                "Logarithmic color-scale values must be greater than zero."
            )

        normalized_values = np.array(
            [self.transform_value(float(value)) for value in numeric_values.flat],
            dtype=float,
        ).reshape(numeric_values.shape)

        colormap = self.to_colormap(
            reverse=reverse,
        )

        return colormap(normalized_values)
