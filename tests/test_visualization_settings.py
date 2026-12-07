import pytest

from chikasui.visualization.settings import (
    ColorScaleSettings,
)


def test_valid_linear_settings():
    settings = ColorScaleSettings(
        minimum=0.0,
        maximum=1.0,
        tick_interval=0.1,
        logarithmic=False,
    )

    settings.validate_range()
    settings.validate_tick_interval()


def test_invalid_range_is_rejected():
    settings = ColorScaleSettings(
        minimum=1.0,
        maximum=0.0,
    )

    with pytest.raises(
        ValueError,
        match="Maximum must be greater",
    ):
        settings.validate_range()


def test_invalid_logarithmic_minimum_is_rejected():
    settings = ColorScaleSettings(
        minimum=0.0,
        maximum=1.0,
        logarithmic=True,
    )

    with pytest.raises(
        ValueError,
        match="greater than zero",
    ):
        settings.validate_range()


def test_invalid_tick_interval_is_rejected():
    settings = ColorScaleSettings(
        tick_interval=0.0,
    )

    with pytest.raises(
        ValueError,
        match="greater than zero",
    ):
        settings.validate_tick_interval()
