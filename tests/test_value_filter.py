import numpy as np
import pytest

from chikasui.visualization.value_filter import (
    ValueFilterMode,
    ValueVisibilityFilter,
    apply_value_visibility_filter,
)


def test_disabled_filter_preserves_values():
    values = np.array(
        [
            1.0,
            2.0,
            np.nan,
        ]
    )

    result = apply_value_visibility_filter(
        values,
        ValueVisibilityFilter(enabled=False),
    )

    assert result[0] == pytest.approx(1.0)
    assert result[1] == pytest.approx(2.0)
    assert np.isnan(result[2])


def test_keep_inside_range():
    values = np.array(
        [
            1.0e-8,
            1.0e-7,
            1.0e-6,
            1.0e-5,
        ]
    )

    result = apply_value_visibility_filter(
        values,
        ValueVisibilityFilter(
            enabled=True,
            mode=(ValueFilterMode.KEEP_INSIDE),
            minimum=1.0e-7,
            maximum=1.0e-6,
        ),
    )

    assert np.isnan(result[0])
    assert result[1] == pytest.approx(1.0e-7)
    assert result[2] == pytest.approx(1.0e-6)
    assert np.isnan(result[3])


def test_keep_outside_range():
    values = np.array(
        [
            0.0,
            1.0,
            2.0,
            3.0,
        ]
    )

    result = apply_value_visibility_filter(
        values,
        ValueVisibilityFilter(
            enabled=True,
            mode=(ValueFilterMode.KEEP_OUTSIDE),
            minimum=1.0,
            maximum=2.0,
        ),
    )

    assert result[0] == pytest.approx(0.0)
    assert np.isnan(result[1])
    assert np.isnan(result[2])
    assert result[3] == pytest.approx(3.0)


def test_minimum_only_filter():
    values = np.array(
        [
            1.0e-8,
            1.0e-7,
            1.0e-6,
        ]
    )

    result = apply_value_visibility_filter(
        values,
        ValueVisibilityFilter(
            enabled=True,
            minimum=1.0e-7,
        ),
    )

    assert np.isnan(result[0])
    assert result[1] == pytest.approx(1.0e-7)
    assert result[2] == pytest.approx(1.0e-6)


def test_filter_does_not_modify_source():
    values = np.array(
        [
            0.0,
            1.0,
        ]
    )
    original = values.copy()

    apply_value_visibility_filter(
        values,
        ValueVisibilityFilter(
            enabled=True,
            minimum=1.0,
        ),
    )

    assert np.array_equal(
        values,
        original,
    )


def test_rejects_reversed_range():
    visibility_filter = ValueVisibilityFilter(
        enabled=True,
        minimum=10.0,
        maximum=1.0,
    )

    with pytest.raises(
        ValueError,
        match="greater than or equal",
    ):
        visibility_filter.validate()
