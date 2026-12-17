"""Download the public double-pendulum recordings and verify their checksums.

The raw CSVs are not stored in this repository. They are fetched from a pinned
commit of the dataset authors' repository into data/raw/ (git-ignored) and
checked against the SHA-256 values in data/manifest.json. See data/SOURCE.md.
"""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    manifest = json.loads((ROOT / "data" / "manifest.json").read_text())
    base = manifest["source_repo"].replace("github.com", "raw.githubusercontent.com")
    base = f"{base}/{manifest['commit']}"
    RAW.mkdir(parents=True, exist_ok=True)
    bad = 0
    for name, entry in manifest["files"].items():
        dst = RAW / name
        if not dst.exists() or sha256(dst) != entry["sha256"]:
            url = f"{base}/{entry['path']}"
            print(f"fetch {url}")
            urllib.request.urlretrieve(url, dst)
        ok = sha256(dst) == entry["sha256"]
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'} {name}")
    if bad:
        print(f"{bad} file(s) failed the checksum", file=sys.stderr)
    return int(bad > 0)


if __name__ == "__main__":
    raise SystemExit(main())
