from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np


class ValueFilterMode(StrEnum):
    """How the configured value interval is interpreted."""

    KEEP_INSIDE = "keep_inside"
    KEEP_OUTSIDE = "keep_outside"


@dataclass(frozen=True)
class ValueVisibilityFilter:
    """Value interval used to mask a displayed result array."""

    enabled: bool = False
    mode: ValueFilterMode = ValueFilterMode.KEEP_INSIDE
    minimum: float | None = None
    maximum: float | None = None

    def validate(
        self,
    ) -> None:
        """Validate filter limits."""
        if self.minimum is not None and not np.isfinite(self.minimum):
            raise ValueError("Visible minimum must be finite.")

        if self.maximum is not None and not np.isfinite(self.maximum):
            raise ValueError("Visible maximum must be finite.")

        if self.minimum is not None and self.maximum is not None and self.maximum < self.minimum:
            raise ValueError("Visible maximum must be greater than or equal to Visible minimum.")


def apply_value_visibility_filter(
    values: np.ndarray,
    visibility_filter: ValueVisibilityFilter,
) -> np.ndarray:
    """
    Return a floating-point copy with hidden values changed to NaN.

    Existing NaN and infinite values remain unavailable.
    """
    visibility_filter.validate()

    result = np.asarray(
        values,
        dtype=float,
    ).copy()

    invalid = ~np.isfinite(result)
    result[invalid] = np.nan

    if not visibility_filter.enabled:
        return result

    if visibility_filter.minimum is None and visibility_filter.maximum is None:
        return result

    inside = np.isfinite(result)

    if visibility_filter.minimum is not None:
        inside &= result >= visibility_filter.minimum

    if visibility_filter.maximum is not None:
        inside &= result <= visibility_filter.maximum

    if visibility_filter.mode == ValueFilterMode.KEEP_INSIDE:
        result[~inside] = np.nan
    else:
        result[inside] = np.nan

    return result
