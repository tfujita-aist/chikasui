from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from chikasui.results.summary import (
    calculate_array_statistics,
    calculate_result_file_summary,
    valid_result_values,
)


@dataclass(frozen=True)
class FakeMetadata:
    times: tuple[float, ...]


class FakeResult:
    def __init__(
        self,
        arrays: dict[
            float,
            np.ndarray,
        ],
    ) -> None:
        self.arrays = arrays
        self.metadata = FakeMetadata(times=tuple(arrays))

    def get_array(
        self,
        time: float | None = None,
    ) -> np.ndarray:
        if time is None:
            time = next(iter(self.arrays))

        return self.arrays[float(time)]


def test_valid_result_values_filters_no_data():
    values = np.array(
        [
            1.0,
            np.nan,
            np.inf,
            -999.0,
            1.0e30,
            2.0,
        ]
    )

    result = valid_result_values(
        values,
        mask_value=-999.0,
    )

    assert np.array_equal(
        result,
        np.array(
            [
                1.0,
                2.0,
            ]
        ),
    )


def test_calculate_array_statistics():
    statistics = calculate_array_statistics(
        np.array(
            [
                1.0,
                2.0,
                3.0,
                4.0,
                np.nan,
            ]
        )
    )

    assert statistics.total_count == 5
    assert statistics.valid_count == 4
    assert statistics.no_data_count == 1
    assert statistics.minimum == pytest.approx(1.0)
    assert statistics.maximum == pytest.approx(4.0)
    assert statistics.mean == pytest.approx(2.5)
    assert statistics.median == pytest.approx(2.5)
    assert statistics.standard_deviation == pytest.approx(
        np.std(
            [
                1.0,
                2.0,
                3.0,
                4.0,
            ]
        )
    )


def test_calculate_result_file_summary():
    result = FakeResult(
        {
            0.0: np.array(
                [
                    [
                        [
                            1.0,
                            2.0,
                        ]
                    ]
                ]
            ),
            1.0: np.array(
                [
                    [
                        [
                            3.0,
                            4.0,
                        ]
                    ]
                ]
            ),
        }
    )

    summary = calculate_result_file_summary(
        result,
        times=(
            0.0,
            1.0,
        ),
    )

    assert summary.time_count == 2
    assert summary.first_time == pytest.approx(0.0)
    assert summary.last_time == pytest.approx(1.0)
    assert summary.statistics.total_count == 4
    assert summary.statistics.mean == pytest.approx(2.5)
    assert summary.statistics.median == pytest.approx(2.5)


def test_empty_valid_array_statistics():
    statistics = calculate_array_statistics(
        np.array(
            [
                np.nan,
                np.inf,
                1.0e30,
            ]
        )
    )

    assert statistics.valid_count == 0
    assert statistics.minimum is None
    assert statistics.maximum is None
    assert statistics.mean is None
    assert statistics.median is None
