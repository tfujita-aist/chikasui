from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


class ResultSummarySource(Protocol):
    """Minimum result-reader interface required for summaries."""

    metadata: object

    def get_array(
        self,
        time: float | None = None,
    ) -> np.ndarray:
        """Return one result array."""


@dataclass(frozen=True)
class ArrayStatistics:
    """Descriptive statistics for an array."""

    total_count: int
    valid_count: int
    no_data_count: int
    minimum: float | None
    maximum: float | None
    mean: float | None
    median: float | None
    standard_deviation: float | None


@dataclass(frozen=True)
class ResultFileSummary:
    """Metadata and statistics for a complete result file."""

    time_count: int
    first_time: float | None
    last_time: float | None
    statistics: ArrayStatistics


def valid_result_values(
    values: np.ndarray,
    *,
    mask_value: float | None = None,
    mask_tolerance: float = 1.0e-6,
) -> np.ndarray:
    """Return finite result values after applying no-data rules."""
    array = np.asarray(
        values,
        dtype=float,
    ).reshape(-1)

    valid_mask = np.isfinite(array)
    valid_mask &= np.abs(array) <= 1.0e29

    if mask_value is not None:
        valid_mask &= ~np.isclose(
            array,
            mask_value,
            rtol=0.0,
            atol=mask_tolerance,
        )

    return array[valid_mask]


def calculate_array_statistics(
    values: np.ndarray,
    *,
    mask_value: float | None = None,
    mask_tolerance: float = 1.0e-6,
) -> ArrayStatistics:
    """Calculate descriptive statistics for one array."""
    array = np.asarray(
        values,
        dtype=float,
    )
    total_count = int(array.size)

    valid = valid_result_values(
        array,
        mask_value=mask_value,
        mask_tolerance=mask_tolerance,
    )

    valid_count = int(valid.size)
    no_data_count = total_count - valid_count

    if valid_count == 0:
        return ArrayStatistics(
            total_count=total_count,
            valid_count=0,
            no_data_count=no_data_count,
            minimum=None,
            maximum=None,
            mean=None,
            median=None,
            standard_deviation=None,
        )

    return ArrayStatistics(
        total_count=total_count,
        valid_count=valid_count,
        no_data_count=no_data_count,
        minimum=float(np.min(valid)),
        maximum=float(np.max(valid)),
        mean=float(np.mean(valid)),
        median=float(np.median(valid)),
        standard_deviation=float(
            np.std(
                valid,
                ddof=0,
            )
        ),
    )


def calculate_result_file_summary(
    result: ResultSummarySource,
    *,
    times: tuple[float, ...],
    mask_value: float | None = None,
    mask_tolerance: float = 1.0e-6,
) -> ResultFileSummary:
    """
    Calculate exact statistics across all times and layers.

    Values are collected after no-data filtering so that the median
    is exact. This can require memory proportional to the number of
    valid result values.
    """
    value_chunks: list[np.ndarray] = []
    total_count = 0

    for time in times:
        array = np.asarray(
            result.get_array(time),
            dtype=float,
        )
        total_count += int(array.size)

        valid = valid_result_values(
            array,
            mask_value=mask_value,
            mask_tolerance=mask_tolerance,
        )

        if valid.size:
            value_chunks.append(valid)

    valid_count = int(sum(chunk.size for chunk in value_chunks))
    no_data_count = total_count - valid_count

    if value_chunks:
        all_valid = np.concatenate(value_chunks)
        statistics = ArrayStatistics(
            total_count=total_count,
            valid_count=valid_count,
            no_data_count=no_data_count,
            minimum=float(np.min(all_valid)),
            maximum=float(np.max(all_valid)),
            mean=float(np.mean(all_valid)),
            median=float(np.median(all_valid)),
            standard_deviation=float(
                np.std(
                    all_valid,
                    ddof=0,
                )
            ),
        )
    else:
        statistics = ArrayStatistics(
            total_count=total_count,
            valid_count=0,
            no_data_count=no_data_count,
            minimum=None,
            maximum=None,
            mean=None,
            median=None,
            standard_deviation=None,
        )

    first_time = float(times[0]) if times else None
    last_time = float(times[-1]) if times else None

    return ResultFileSummary(
        time_count=len(times),
        first_time=first_time,
        last_time=last_time,
        statistics=statistics,
    )
