from __future__ import annotations

from pathlib import Path

from chikasui.readers.arrays import open_head, open_ucn
from chikasui.readers.modpath import open_endpoint, open_pathline


def open_result(path: str | Path):
    p = Path(path)
    suffix = p.suffix.lower()
    name = p.name.lower()
    if suffix == ".ucn" or name.startswith("mt3d") and name.endswith(".ucn"):
        return open_ucn(p)
    if suffix in {".pth", ".mppth", ".pathline"}:
        return open_pathline(p)
    if suffix in {".ept", ".mpend", ".endpoint"}:
        return open_endpoint(p)
    return open_head(p)
