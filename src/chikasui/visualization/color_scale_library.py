from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from chikasui.visualization.colormaps import (
    AxisScale,
    ColorInterval,
    ColorScaleValidationError,
    CustomColorScale,
    RangeStyle,
    RangeStyleMode,
    normalize_color,
)

SCHEMA_VERSION = 1
COLOR_SCALE_FILE_SUFFIX = ".chikasui-colors.json"


class ColorScaleLibraryError(ValueError):
    """Base error for color-scale library operations."""


class ColorScaleLibraryFormatError(ColorScaleLibraryError):
    """Raised when a library file has an invalid format."""


class UnsupportedColorScaleSchemaError(ColorScaleLibraryError):
    """Raised when a library uses an unsupported schema."""


class DuplicateColorScaleIdError(ColorScaleLibraryError):
    """Raised when two scales use the same UUID."""


class DuplicateColorScaleNameError(ColorScaleLibraryError):
    """Raised when two scales use the same name."""


class ColorScaleNotFoundError(ColorScaleLibraryError):
    """Raised when a requested scale does not exist."""


@dataclass
class ColorScaleLibrary:
    """A portable collection of custom color scales."""

    scales: list[CustomColorScale] = field(default_factory=list)
    path: Path | None = None
    modified: bool = False

    def __post_init__(self) -> None:
        self.scales = list(self.scales)
        self.validate()

    def validate(self) -> None:
        """Validate all scales and library-wide uniqueness."""
        ids: set[str] = set()
        names: set[str] = set()

        for scale in self.scales:
            scale.validate()

            if scale.id in ids:
                raise DuplicateColorScaleIdError(f"Duplicate color-scale ID: {scale.id}")

            normalized_name = self._normalize_name(scale.name)

            if normalized_name in names:
                raise DuplicateColorScaleNameError(f"Duplicate color-scale name: {scale.name}")

            ids.add(scale.id)
            names.add(normalized_name)

    @staticmethod
    def _normalize_name(name: str) -> str:
        """Normalize a name for duplicate detection."""
        return name.strip().casefold()

    def get(
        self,
        scale_id: str,
    ) -> CustomColorScale:
        """Return a scale by UUID."""
        for scale in self.scales:
            if scale.id == scale_id:
                return scale

        raise ColorScaleNotFoundError(f"Color scale not found: {scale_id}")

    def find_by_name(
        self,
        name: str,
    ) -> CustomColorScale | None:
        """Return a scale by case-insensitive name."""
        normalized = self._normalize_name(name)

        for scale in self.scales:
            if self._normalize_name(scale.name) == normalized:
                return scale

        return None

    def add(
        self,
        scale: CustomColorScale,
    ) -> None:
        """Add a new custom color scale."""
        scale.validate()

        if any(existing.id == scale.id for existing in self.scales):
            raise DuplicateColorScaleIdError(f"Duplicate color-scale ID: {scale.id}")

        if self.find_by_name(scale.name) is not None:
            raise DuplicateColorScaleNameError(f"Duplicate color-scale name: {scale.name}")

        self.scales.append(scale)
        self.modified = True

    def update(
        self,
        scale: CustomColorScale,
    ) -> None:
        """Replace an existing scale with the same UUID."""
        scale.validate()

        target_index: int | None = None

        for index, existing in enumerate(self.scales):
            if existing.id == scale.id:
                target_index = index
                break

        if target_index is None:
            raise ColorScaleNotFoundError(f"Color scale not found: {scale.id}")

        normalized_name = self._normalize_name(scale.name)

        for existing in self.scales:
            if existing.id == scale.id:
                continue

            if self._normalize_name(existing.name) == normalized_name:
                raise DuplicateColorScaleNameError(f"Duplicate color-scale name: {scale.name}")

        self.scales[target_index] = scale
        self.modified = True

    def remove(
        self,
        scale_id: str,
    ) -> CustomColorScale:
        """Remove and return a scale by UUID."""
        for index, scale in enumerate(self.scales):
            if scale.id == scale_id:
                removed = self.scales.pop(index)
                self.modified = True
                return removed

        raise ColorScaleNotFoundError(f"Color scale not found: {scale_id}")

    def duplicate(
        self,
        scale_id: str,
        *,
        name: str | None = None,
    ) -> CustomColorScale:
        """Duplicate a scale and add it to the library."""
        source = self.get(scale_id)

        duplicate_name = name if name is not None else self.next_copy_name(source.name)

        duplicate = source.duplicate(name=duplicate_name)
        self.add(duplicate)

        return duplicate

    def next_copy_name(
        self,
        source_name: str,
    ) -> str:
        """Return an unused copy name."""
        candidate = f"{source_name} copy"

        if self.find_by_name(candidate) is None:
            return candidate

        number = 2

        while True:
            candidate = f"{source_name} copy {number}"

            if self.find_by_name(candidate) is None:
                return candidate

            number += 1

    def to_dict(self) -> dict[str, Any]:
        """Convert the library to a JSON-compatible mapping."""
        self.validate()

        return {
            "schema_version": SCHEMA_VERSION,
            "scales": [_scale_to_dict(scale) for scale in self.scales],
        }

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        *,
        path: Path | None = None,
    ) -> ColorScaleLibrary:
        """Create a library from a decoded JSON mapping."""
        if not isinstance(data, dict):
            raise ColorScaleLibraryFormatError("Color-scale library root must be a JSON object.")

        schema_version = data.get("schema_version")

        if schema_version != SCHEMA_VERSION:
            raise UnsupportedColorScaleSchemaError(
                f"Unsupported color-scale library schema version: {schema_version}"
            )

        scales_data = data.get("scales")

        if not isinstance(scales_data, list):
            raise ColorScaleLibraryFormatError('"scales" must be a JSON array.')

        scales = [
            _scale_from_dict(
                item,
                item_index=index,
            )
            for index, item in enumerate(scales_data)
        ]

        return cls(
            scales=scales,
            path=path,
            modified=False,
        )

    @classmethod
    def load(
        cls,
        path: str | Path,
    ) -> ColorScaleLibrary:
        """Load a color-scale library from a JSON file."""
        file_path = Path(path).expanduser()

        try:
            text = file_path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ColorScaleLibraryError(
                f"Could not read color-scale library: {file_path}"
            ) from exc

        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ColorScaleLibraryFormatError(
                f"Invalid JSON in color-scale library at line {exc.lineno}, column {exc.colno}."
            ) from exc

        return cls.from_dict(
            data,
            path=file_path,
        )

    def save(
        self,
        path: str | Path | None = None,
    ) -> Path:
        """
        Save the library atomically.

        If path is omitted, the current library path is used.
        """
        if path is None:
            if self.path is None:
                raise ColorScaleLibraryError("A file path is required for the first save.")

            target = self.path
        else:
            target = Path(path).expanduser()

        target = target.resolve()
        target.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.validate()

        payload = json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            indent=2,
        )
        payload += "\n"

        temporary_path: Path | None = None

        try:
            file_descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".{target.name}.",
                suffix=".tmp",
                dir=target.parent,
                text=True,
            )
            temporary_path = Path(temporary_name)

            with os.fdopen(
                file_descriptor,
                mode="w",
                encoding="utf-8",
                newline="\n",
            ) as file_object:
                file_object.write(payload)
                file_object.flush()
                os.fsync(file_object.fileno())

            os.replace(
                temporary_path,
                target,
            )
        except OSError as exc:
            raise ColorScaleLibraryError(f"Could not save color-scale library: {target}") from exc
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()

        self.path = target
        self.modified = False

        return target


def _range_style_to_dict(
    style: RangeStyle,
) -> dict[str, Any]:
    """Convert one range style to JSON-compatible data."""
    normalized = style.normalized()

    data: dict[str, Any] = {
        "mode": normalized.mode.value,
    }

    if normalized.mode == RangeStyleMode.COLOR:
        data["color"] = normalized.color

    return data


def _scale_to_dict(
    scale: CustomColorScale,
) -> dict[str, Any]:
    """Convert one scale to a JSON-compatible mapping."""
    scale.validate()

    return {
        "id": scale.id,
        "name": scale.name.strip(),
        "axis_scale": scale.axis_scale.value,
        "under_style": _range_style_to_dict(scale.under_style),
        "over_style": _range_style_to_dict(scale.over_style),
        "intervals": [
            {
                "minimum": interval.minimum,
                "minimum_color": normalize_color(interval.minimum_color),
                "maximum": interval.maximum,
                "maximum_color": normalize_color(interval.maximum_color),
            }
            for interval in scale.intervals
        ],
    }


def _range_style_from_dict(
    data: Any,
    *,
    field_name: str,
    scale_index: int,
) -> RangeStyle:
    """Read one optional under or over range style."""
    if data is None:
        return RangeStyle.endpoint()

    if not isinstance(
        data,
        dict,
    ):
        raise ColorScaleLibraryFormatError(
            f'Scale entry {scale_index} field "{field_name}" must be a JSON object.'
        )

    mode_value = data.get("mode")

    try:
        mode = RangeStyleMode(mode_value)
    except (
        TypeError,
        ValueError,
    ) as exc:
        raise ColorScaleLibraryFormatError(
            f'Scale entry {scale_index} field "{field_name}" has an invalid mode: "{mode_value}".'
        ) from exc

    color = data.get("color")

    if color is not None and not isinstance(
        color,
        str,
    ):
        raise ColorScaleLibraryFormatError(
            f'Scale entry {scale_index} field "{field_name}.color" must be a string.'
        )

    try:
        return RangeStyle(
            mode=mode,
            color=color,
        ).normalized()
    except ColorScaleValidationError as exc:
        raise ColorScaleLibraryFormatError(
            f"Invalid {field_name} in scale {scale_index}: {exc}"
        ) from exc


def _scale_from_dict(
    data: Any,
    *,
    item_index: int,
) -> CustomColorScale:
    """Create one scale from a JSON-compatible mapping."""
    if not isinstance(data, dict):
        raise ColorScaleLibraryFormatError(f"Scale entry {item_index} must be a JSON object.")

    try:
        scale_id = data["id"]
        name = data["name"]
        axis_scale_value = data["axis_scale"]
        intervals_data = data["intervals"]
        under_style = _range_style_from_dict(
            data.get("under_style"),
            field_name="under_style",
            scale_index=item_index,
        )
        over_style = _range_style_from_dict(
            data.get("over_style"),
            field_name="over_style",
            scale_index=item_index,
        )
    except KeyError as exc:
        missing_key = exc.args[0]

        raise ColorScaleLibraryFormatError(
            f'Scale entry {item_index} is missing "{missing_key}".'
        ) from exc

    if not isinstance(scale_id, str):
        raise ColorScaleLibraryFormatError(f"Scale entry {item_index} ID must be a string.")

    if not isinstance(name, str):
        raise ColorScaleLibraryFormatError(f"Scale entry {item_index} name must be a string.")

    try:
        axis_scale = AxisScale(axis_scale_value)
    except (TypeError, ValueError) as exc:
        raise ColorScaleLibraryFormatError(
            f'Scale entry {item_index} has an invalid axis_scale: "{axis_scale_value}".'
        ) from exc

    if not isinstance(intervals_data, list):
        raise ColorScaleLibraryFormatError(
            f"Scale entry {item_index} intervals must be a JSON array."
        )

    intervals = [
        _interval_from_dict(
            interval_data,
            scale_index=item_index,
            interval_index=interval_index,
        )
        for interval_index, interval_data in enumerate(intervals_data)
    ]

    try:
        normalized_intervals = tuple(
            ColorInterval(
                minimum=interval.minimum,
                minimum_color=normalize_color(interval.minimum_color),
                maximum=interval.maximum,
                maximum_color=normalize_color(interval.maximum_color),
            )
            for interval in intervals
        )

        scale = CustomColorScale(
            id=scale_id,
            name=name.strip(),
            axis_scale=axis_scale,
            intervals=normalized_intervals,
            under_style=under_style,
            over_style=over_style,
        )
        scale.validate()
    except ColorScaleValidationError as exc:
        raise ColorScaleLibraryFormatError(
            f"Invalid color scale at index {item_index}: {exc}"
        ) from exc

    return scale


def _interval_from_dict(
    data: Any,
    *,
    scale_index: int,
    interval_index: int,
) -> ColorInterval:
    """Create one interval from a JSON-compatible mapping."""
    if not isinstance(data, dict):
        raise ColorScaleLibraryFormatError(
            f"Interval {interval_index} in scale {scale_index} must be a JSON object."
        )

    required_keys = (
        "minimum",
        "minimum_color",
        "maximum",
        "maximum_color",
    )

    for key in required_keys:
        if key not in data:
            raise ColorScaleLibraryFormatError(
                f'Interval {interval_index} in scale {scale_index} is missing "{key}".'
            )

    minimum = _read_number(
        data["minimum"],
        field_name="minimum",
        scale_index=scale_index,
        interval_index=interval_index,
    )
    maximum = _read_number(
        data["maximum"],
        field_name="maximum",
        scale_index=scale_index,
        interval_index=interval_index,
    )

    minimum_color = data["minimum_color"]
    maximum_color = data["maximum_color"]

    if not isinstance(minimum_color, str):
        raise ColorScaleLibraryFormatError(
            f"Interval {interval_index} in scale {scale_index} minimum_color must be a string."
        )

    if not isinstance(maximum_color, str):
        raise ColorScaleLibraryFormatError(
            f"Interval {interval_index} in scale {scale_index} maximum_color must be a string."
        )

    return ColorInterval(
        minimum=minimum,
        minimum_color=minimum_color,
        maximum=maximum,
        maximum_color=maximum_color,
    )


def _read_number(
    value: Any,
    *,
    field_name: str,
    scale_index: int,
    interval_index: int,
) -> float:
    """Read an integer or float JSON field as float."""
    if isinstance(value, bool) or not isinstance(
        value,
        (int, float),
    ):
        raise ColorScaleLibraryFormatError(
            "Interval "
            f"{interval_index} in scale "
            f"{scale_index} field "
            f'"{field_name}" must be numeric.'
        )

    return float(value)
