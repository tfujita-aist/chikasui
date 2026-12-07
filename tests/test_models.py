import numpy as np

from chikasui.core.models import GridDefinition


def test_grid_extent():
    grid = GridDefinition(
        nlay=1,
        nrow=2,
        ncol=3,
        delr=np.array([10.0, 20.0, 30.0]),
        delc=np.array([5.0, 15.0]),
        top=np.zeros((2, 3)),
        botm=np.zeros((1, 2, 3)),
        xorigin=100.0,
        yorigin=200.0,
    )
    assert grid.extent == (100.0, 160.0, 200.0, 220.0)
