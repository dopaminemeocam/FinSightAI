"""
test_download_data.py - tools/download_data.py with local file:// URLs (no network needed).
"""

import json
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root

from tools import download_data as dd


def main():
    tmp = Path(tempfile.mkdtemp())
    root = tmp / "repo"; root.mkdir()
    store = tmp / "store"; store.mkdir()
    (store / "w.pt").write_bytes(b"weights")
    with zipfile.ZipFile(store / "data.zip", "w") as z:
        z.writestr("ALL/img_1.txt", "label")
    sha = dd.sha256_of(store / "w.pt")
    man = {"sources": [
        {"name": "w", "dest": "models/w.pt", "url": (store / "w.pt").as_uri(), "sha256": sha, "access": "public"},
        {"name": "bad", "dest": "models/bad.pt", "url": (store / "w.pt").as_uri(), "sha256": "0" * 64, "access": "public"},
        {"name": "ds", "dest": "data/data.zip", "extract_to": "data/x", "url": (store / "data.zip").as_uri(),
         "sha256": "", "access": "public"},
        {"name": "req", "dest": "validation/images", "url": "", "sha256": "", "access": "request", "owner": "someone"},
    ]}
    mpath = tmp / "m.json"; mpath.write_text(json.dumps(man), encoding="utf-8")
    args = ["--manifest", str(mpath), "--root", str(root)]

    assert dd.main(["w", *args]) == 0 and (root / "models/w.pt").read_bytes() == b"weights"
    src = dd.load_manifest(mpath)
    assert dd.status(src["w"], root) == "hash OK"
    (root / "models/w.pt").write_bytes(b"changed")
    assert dd.status(src["w"], root) == "hash MISMATCH"
    try:                                                      # wrong checksum: refused, nothing kept
        dd.main(["bad", *args]); raise AssertionError("mismatch not detected")
    except SystemExit as e:
        assert "mismatch" in str(e) and not (root / "models/bad.pt").exists()
    assert dd.main(["ds", *args]) == 0 and (root / "data/x/ALL/img_1.txt").read_text() == "label"
    assert dd.main(["req", *args]) == 1                       # no URL -> instructions, exit 1
    assert dd.status(src["req"], root) == "missing"
    assert dd.main(["--list", *args]) == 0
    # the real manifest: valid JSON, no tokens or private share links, known access values
    real = dd.load_manifest()
    for s in real.values():
        assert s["access"] in ("public", "permission", "request"), s
        assert "share/" not in s.get("url", "") and "token" not in json.dumps(s).lower(), s
    assert real["yolo_weights"]["sha256"]
    print("DOWNLOAD DATA: ALL TESTS PASSED")


if __name__ == "__main__":
    main()
