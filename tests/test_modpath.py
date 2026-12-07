from pathlib import Path

import numpy as np

from chikasui.readers.modpath import (
    EndpointResult,
    PathlineResult,
)


def test_pathline_result_reports_particle_groups():
    result = PathlineResult(
        path=Path("model.pth"),
        particles=[
            np.array([(1,)]),
            np.array([(2,)]),
        ],
    )

    assert result.kind == "MODPATH pathline"
    assert len(result.particles) == 2


def test_endpoint_result_reports_endpoints():
    result = EndpointResult(
        path=Path("model.ept"),
        endpoints=np.array(
            [(1,), (2,), (3,)],
        ),
    )

    assert result.kind == "MODPATH endpoint"
    assert len(result.endpoints) == 3
