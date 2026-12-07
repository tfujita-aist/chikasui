from pathlib import Path

import chikasui.readers.detect as detect


def test_detects_ucn(monkeypatch):
    monkeypatch.setattr(detect, "open_ucn", lambda p: ("ucn", Path(p)))
    assert detect.open_result("MT3D001.UCN")[0] == "ucn"


def test_unknown_defaults_to_head(monkeypatch):
    monkeypatch.setattr(detect, "open_head", lambda p: ("head", Path(p)))
    assert detect.open_result("result.hff")[0] == "head"
