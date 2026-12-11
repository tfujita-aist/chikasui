from chikasui.gui.dialogs.result_summary import (
    ResultSummaryDialog,
)
from chikasui.results.summary import (
    ArrayStatistics,
    ResultFileSummary,
)


def make_statistics() -> ArrayStatistics:
    return ArrayStatistics(
        total_count=10,
        valid_count=8,
        no_data_count=2,
        minimum=1.0,
        maximum=8.0,
        mean=4.5,
        median=4.5,
        standard_deviation=2.291287847,
    )


def test_result_summary_dialog_can_be_created(
    qtbot,
):
    dialog = ResultSummaryDialog(
        file_path="/tmp/result.ucn",
        kind="MT3D concentration",
        label="Concentration",
        precision="single",
        shape=(
            2,
            3,
            4,
        ),
        file_summary=(
            ResultFileSummary(
                time_count=5,
                first_time=0.0,
                last_time=100.0,
                statistics=(make_statistics()),
            )
        ),
        current_statistics=(make_statistics()),
        current_time=50.0,
        current_layer=2,
    )
    qtbot.addWidget(dialog)

    assert dialog.windowTitle() == "Result Summary"
