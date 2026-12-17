import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_manifest_is_pinned_and_checksummed():
    m = json.loads((ROOT / "data" / "manifest.json").read_text())
    assert re.fullmatch(r"[0-9a-f]{40}", m["commit"])
    names = [n for n in m["files"] if n.startswith("trajectory_")]
    assert len(names) == 14
    for entry in m["files"].values():
        assert re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])


def test_split_is_by_trajectory_and_disjoint():
    from mjsysid.split import ALL, TEST, TRAIN

    assert set(TRAIN).isdisjoint(TEST)
    assert sorted(TRAIN + TEST) == sorted(ALL)
