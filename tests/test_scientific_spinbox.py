import pytest

from chikasui.gui.scientific_spinbox import ScientificDoubleSpinBox


@pytest.mark.parametrize(
    "value",
    [
        1.0e-35,
        4.2e-18,
        0.0,
        1.23456789,
        9.5e20,
        -999.0,
    ],
)
def test_scientific_value_round_trip(
    qtbot,
    value,
):
    spinbox = ScientificDoubleSpinBox()
    qtbot.addWidget(spinbox)

    spinbox.setValue(value)

    assert spinbox.value() == pytest.approx(value)
