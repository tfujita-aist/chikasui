from pathlib import Path

import pytest

from chikasui.readers import detect


def test_detects_ucn(monkeypatch):
    monkeypatch.setattr(detect, "open_ucn", lambda p: ("ucn", Path(p)))
    assert detect.open_result("MT3D001.UCN")[0] == "ucn"


def test_hff_is_opened_as_head(monkeypatch):
    monkeypatch.setattr(
        detect,
        "open_head",
        lambda p: ("head", Path(p)),
    )

    assert detect.open_result("result.hff")[0] == "head"


def test_unknown_extension_is_rejected():
    with pytest.raises(
        detect.UnsupportedResultFormatError,
        match="Unsupported result file extension",
    ):
        detect.open_result("result.xyz")
