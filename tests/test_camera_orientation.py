import numpy as np
import pytest

from chikasui.visualization.camera_orientation import (
    CameraAngles,
    angles_from_camera,
    camera_vectors,
)


@pytest.mark.parametrize(
    "angles", [CameraAngles(45, 30, 0), CameraAngles(270, -25, 40), CameraAngles(0, 90, 0)]
)
def test_camera_angles_roundtrip(angles):
    position, up = camera_vectors(angles, (10, 20, 30), 100)
    actual = angles_from_camera(position, (10, 20, 30), up)
    assert (
        actual.azimuth == pytest.approx(angles.azimuth, abs=1e-6)
        if abs(angles.elevation) < 90
        else True
    )
    assert actual.elevation == pytest.approx(angles.elevation, abs=1e-6)
    assert actual.roll == pytest.approx(angles.roll, abs=1e-6)


def test_camera_distance_preserved():
    position, _ = camera_vectors(CameraAngles(90, 20, 10), (1, 2, 3), 50)
    assert np.linalg.norm(np.asarray(position) - [1, 2, 3]) == pytest.approx(50)


def test_camera_rejects_invalid_elevation():
    with pytest.raises(ValueError, match="elevation"):
        CameraAngles(0, 100, 0).validate()
