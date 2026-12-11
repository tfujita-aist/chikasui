from __future__ import annotations

import json
from pathlib import Path

import pytest

from chikasui.visualization.color_scale_library import (
    SCHEMA_VERSION,
    ColorScaleLibrary,
    ColorScaleLibraryError,
    ColorScaleLibraryFormatError,
    ColorScaleNotFoundError,
    DuplicateColorScaleIdError,
    DuplicateColorScaleNameError,
    UnsupportedColorScaleSchemaError,
)
from chikasui.visualization.colormaps import (
    AxisScale,
    ColorInterval,
    CustomColorScale,
    RangeStyle,
    RangeStyleMode,
)


def make_scale(
    *,
    name: str = "PFOS",
    scale_id: str | None = None,
) -> CustomColorScale:
    scale = CustomColorScale.create(
        name=name,
        axis_scale=AxisScale.LINEAR,
        intervals=[
            ColorInterval(
                minimum=0.0,
                minimum_color="blue",
                maximum=0.01,
                maximum_color="blue",
            ),
            ColorInterval(
                minimum=0.01,
                minimum_color="blue",
                maximum=1.0,
                maximum_color="red",
            ),
        ],
    )

    if scale_id is None:
        return scale

    return CustomColorScale(
        id=scale_id,
        name=scale.name,
        axis_scale=scale.axis_scale,
        intervals=scale.intervals,
    )


def test_empty_library_is_valid():
    library = ColorScaleLibrary()

    assert library.scales == []
    assert library.path is None
    assert not library.modified


def test_add_scale_marks_library_modified():
    library = ColorScaleLibrary()
    scale = make_scale()

    library.add(scale)

    assert library.get(scale.id) == scale
    assert library.modified


def test_duplicate_id_is_rejected():
    scale = make_scale()
    duplicate_id = CustomColorScale(
        id=scale.id,
        name="Another name",
        axis_scale=scale.axis_scale,
        intervals=scale.intervals,
    )

    library = ColorScaleLibrary(
        scales=[scale],
    )

    with pytest.raises(
        DuplicateColorScaleIdError,
        match="Duplicate color-scale ID",
    ):
        library.add(duplicate_id)


def test_duplicate_name_is_case_insensitive():
    library = ColorScaleLibrary(
        scales=[
            make_scale(name="PFOS"),
        ],
    )

    with pytest.raises(
        DuplicateColorScaleNameError,
        match="Duplicate color-scale name",
    ):
        library.add(make_scale(name=" pfos "))


def test_update_replaces_existing_scale():
    original = make_scale(name="Original")
    library = ColorScaleLibrary(
        scales=[original],
    )

    updated = CustomColorScale(
        id=original.id,
        name="Updated",
        axis_scale=AxisScale.LOGARITHMIC,
        intervals=(
            ColorInterval(
                minimum=1.0e-6,
                minimum_color="navy",
                maximum=1.0,
                maximum_color="red",
            ),
        ),
    )

    library.update(updated)

    assert library.get(original.id) == updated
    assert library.modified


def test_update_rejects_missing_scale():
    library = ColorScaleLibrary()
    scale = make_scale()

    with pytest.raises(
        ColorScaleNotFoundError,
        match="Color scale not found",
    ):
        library.update(scale)


def test_remove_returns_removed_scale():
    scale = make_scale()
    library = ColorScaleLibrary(
        scales=[scale],
    )

    removed = library.remove(scale.id)

    assert removed == scale
    assert library.scales == []
    assert library.modified


def test_remove_rejects_missing_scale():
    library = ColorScaleLibrary()

    with pytest.raises(
        ColorScaleNotFoundError,
        match="Color scale not found",
    ):
        library.remove("missing-id")


def test_duplicate_creates_unique_name_and_id():
    original = make_scale(name="PFOS scale")
    library = ColorScaleLibrary(
        scales=[original],
    )

    first_copy = library.duplicate(original.id)
    second_copy = library.duplicate(original.id)

    assert first_copy.id != original.id
    assert second_copy.id != original.id
    assert first_copy.id != second_copy.id
    assert first_copy.name == "PFOS scale copy"
    assert second_copy.name == "PFOS scale copy 2"


def test_to_dict_normalizes_colors():
    library = ColorScaleLibrary(
        scales=[
            CustomColorScale.create(
                name="Colors",
                axis_scale=AxisScale.LINEAR,
                intervals=[
                    ColorInterval(
                        minimum=0.0,
                        minimum_color="blue",
                        maximum=1.0,
                        maximum_color="255, 0, 0",
                    ),
                ],
            ),
        ],
    )

    data = library.to_dict()
    interval = data["scales"][0]["intervals"][0]

    assert interval["minimum_color"] == "#0000ff"
    assert interval["maximum_color"] == "#ff0000"


def test_from_dict_normalizes_colors():
    scale = make_scale()

    data = {
        "schema_version": SCHEMA_VERSION,
        "scales": [
            {
                "id": scale.id,
                "name": "  Imported colors  ",
                "axis_scale": "linear",
                "intervals": [
                    {
                        "minimum": 0.0,
                        "minimum_color": "blue",
                        "maximum": 0.5,
                        "maximum_color": "#F00",
                    },
                    {
                        "minimum": 0.5,
                        "minimum_color": ("rgb(0, 255, 0)"),
                        "maximum": 1.0,
                        "maximum_color": ("255, 255, 255"),
                    },
                ],
            }
        ],
    }

    library = ColorScaleLibrary.from_dict(data)
    loaded = library.scales[0]

    assert loaded.name == "Imported colors"
    assert loaded.intervals[0].minimum_color == "#0000ff"
    assert loaded.intervals[0].maximum_color == "#ff0000"
    assert loaded.intervals[1].minimum_color == "#00ff00"
    assert loaded.intervals[1].maximum_color == "#ffffff"


def test_save_and_load_round_trip(
    tmp_path: Path,
):
    path = tmp_path / "nested" / "PFOS.chikasui-colors.json"

    original = ColorScaleLibrary(
        scales=[
            make_scale(name="PFOS"),
            CustomColorScale.create(
                name="Log scale",
                axis_scale=AxisScale.LOGARITHMIC,
                intervals=[
                    ColorInterval(
                        minimum=1.0e-6,
                        minimum_color="navy",
                        maximum=1.0e-3,
                        maximum_color="cyan",
                    ),
                    ColorInterval(
                        minimum=1.0e-3,
                        minimum_color="yellow",
                        maximum=1.0,
                        maximum_color="red",
                    ),
                ],
            ),
        ],
    )

    saved_path = original.save(path)

    assert saved_path == path.resolve()
    assert original.path == path.resolve()
    assert not original.modified
    assert path.exists()

    loaded = ColorScaleLibrary.load(path)

    assert loaded.path == path
    assert not loaded.modified
    assert loaded.scales == original.scales


def test_save_without_path_is_rejected():
    library = ColorScaleLibrary()

    with pytest.raises(
        ColorScaleLibraryError,
        match="file path is required",
    ):
        library.save()


def test_save_uses_existing_library_path(
    tmp_path: Path,
):
    path = tmp_path / "scales.chikasui-colors.json"
    library = ColorScaleLibrary(scales=[make_scale()])

    library.save(path)
    library.add(make_scale(name="Second"))
    second_path = library.save()

    assert second_path == path.resolve()
    assert not library.modified

    loaded = ColorScaleLibrary.load(path)

    assert len(loaded.scales) == 2


def test_saved_json_has_schema_version(
    tmp_path: Path,
):
    path = tmp_path / "scales.chikasui-colors.json"
    library = ColorScaleLibrary(scales=[make_scale()])

    library.save(path)

    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["schema_version"] == SCHEMA_VERSION


def test_invalid_json_is_rejected(
    tmp_path: Path,
):
    path = tmp_path / "broken.chikasui-colors.json"
    path.write_text(
        "{not valid json",
        encoding="utf-8",
    )

    with pytest.raises(
        ColorScaleLibraryFormatError,
        match="Invalid JSON",
    ):
        ColorScaleLibrary.load(path)


def test_unsupported_schema_is_rejected(
    tmp_path: Path,
):
    path = tmp_path / "future.chikasui-colors.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 999,
                "scales": [],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(
        UnsupportedColorScaleSchemaError,
        match="schema version",
    ):
        ColorScaleLibrary.load(path)


def test_missing_scale_field_is_rejected():
    data = {
        "schema_version": SCHEMA_VERSION,
        "scales": [
            {
                "id": "missing-fields",
            }
        ],
    }

    with pytest.raises(
        ColorScaleLibraryFormatError,
        match="is missing",
    ):
        ColorScaleLibrary.from_dict(data)


def test_invalid_axis_scale_is_rejected():
    scale = make_scale()

    data = {
        "schema_version": SCHEMA_VERSION,
        "scales": [
            {
                "id": scale.id,
                "name": scale.name,
                "axis_scale": "invalid",
                "intervals": [],
            }
        ],
    }

    with pytest.raises(
        ColorScaleLibraryFormatError,
        match="invalid axis_scale",
    ):
        ColorScaleLibrary.from_dict(data)


def test_boolean_is_not_accepted_as_number():
    scale = make_scale()

    data = {
        "schema_version": SCHEMA_VERSION,
        "scales": [
            {
                "id": scale.id,
                "name": scale.name,
                "axis_scale": "linear",
                "intervals": [
                    {
                        "minimum": False,
                        "minimum_color": "blue",
                        "maximum": 1.0,
                        "maximum_color": "red",
                    }
                ],
            }
        ],
    }

    with pytest.raises(
        ColorScaleLibraryFormatError,
        match="must be numeric",
    ):
        ColorScaleLibrary.from_dict(data)


def test_duplicate_names_in_file_are_rejected():
    first = make_scale(name="PFOS")
    second = make_scale(name="pfos")

    data = {
        "schema_version": SCHEMA_VERSION,
        "scales": [
            {
                "id": first.id,
                "name": first.name,
                "axis_scale": first.axis_scale.value,
                "intervals": [
                    {
                        "minimum": 0.0,
                        "minimum_color": "blue",
                        "maximum": 1.0,
                        "maximum_color": "red",
                    }
                ],
            },
            {
                "id": second.id,
                "name": second.name,
                "axis_scale": second.axis_scale.value,
                "intervals": [
                    {
                        "minimum": 0.0,
                        "minimum_color": "blue",
                        "maximum": 1.0,
                        "maximum_color": "red",
                    }
                ],
            },
        ],
    }

    with pytest.raises(
        DuplicateColorScaleNameError,
        match="Duplicate color-scale name",
    ):
        ColorScaleLibrary.from_dict(data)


def test_atomic_save_leaves_no_temporary_file(
    tmp_path: Path,
):
    path = tmp_path / "scales.chikasui-colors.json"
    library = ColorScaleLibrary(scales=[make_scale()])

    library.save(path)

    temporary_files = list(tmp_path.glob(f".{path.name}.*.tmp"))

    assert temporary_files == []


def test_to_dict_includes_range_styles():
    scale = CustomColorScale.create(
        name="Styled",
        axis_scale=AxisScale.LINEAR,
        intervals=[
            ColorInterval(
                minimum=0.0,
                minimum_color="blue",
                maximum=1.0,
                maximum_color="red",
            ),
        ],
        under_style=(RangeStyle.specified_color("white")),
        over_style=RangeStyle.transparent(),
    )

    data = ColorScaleLibrary(scales=[scale]).to_dict()
    scale_data = data["scales"][0]

    assert scale_data["under_style"] == {
        "mode": "color",
        "color": "#ffffff",
    }
    assert scale_data["over_style"] == {
        "mode": "transparent",
    }


def test_from_dict_defaults_missing_range_styles():
    scale = make_scale()

    data = {
        "schema_version": SCHEMA_VERSION,
        "scales": [
            {
                "id": scale.id,
                "name": scale.name,
                "axis_scale": (scale.axis_scale.value),
                "intervals": [
                    {
                        "minimum": 0.0,
                        "minimum_color": "blue",
                        "maximum": 1.0,
                        "maximum_color": "red",
                    }
                ],
            }
        ],
    }

    loaded = ColorScaleLibrary.from_dict(data).scales[0]

    assert loaded.under_style.mode == RangeStyleMode.ENDPOINT
    assert loaded.over_style.mode == RangeStyleMode.ENDPOINT


def test_from_dict_loads_range_styles():
    scale = make_scale()

    data = {
        "schema_version": SCHEMA_VERSION,
        "scales": [
            {
                "id": scale.id,
                "name": scale.name,
                "axis_scale": "linear",
                "under_style": {
                    "mode": "color",
                    "color": "white",
                },
                "over_style": {
                    "mode": "transparent",
                },
                "intervals": [
                    {
                        "minimum": 0.0,
                        "minimum_color": "blue",
                        "maximum": 1.0,
                        "maximum_color": "red",
                    }
                ],
            }
        ],
    }

    loaded = ColorScaleLibrary.from_dict(data).scales[0]

    assert loaded.under_style == (RangeStyle.specified_color("white"))
    assert loaded.over_style == (RangeStyle.transparent())


def test_invalid_range_style_mode_is_rejected():
    scale = make_scale()

    data = {
        "schema_version": SCHEMA_VERSION,
        "scales": [
            {
                "id": scale.id,
                "name": scale.name,
                "axis_scale": "linear",
                "under_style": {
                    "mode": "invalid",
                },
                "intervals": [
                    {
                        "minimum": 0.0,
                        "minimum_color": "blue",
                        "maximum": 1.0,
                        "maximum_color": "red",
                    }
                ],
            }
        ],
    }

    with pytest.raises(
        ColorScaleLibraryFormatError,
        match="invalid mode",
    ):
        ColorScaleLibrary.from_dict(data)
