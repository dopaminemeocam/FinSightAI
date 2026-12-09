"""
download_data.py - fetch the data and model files that are not kept in git.

The list of files is in tools/data_sources.json (name, destination, URL, SHA-256, access).
Entries without a URL are not published yet: the script prints where the file(s) should go.

    py -3.10 tools/download_data.py --list                 # what is needed, what is present, hashes OK?
    py -3.10 tools/download_data.py yolo_weights           # download one entry
    py -3.10 tools/download_data.py --all                  # download every entry that has a URL
    py -3.10 tools/download_data.py --hash yolo_weights    # print the SHA-256 of a local file (to fill the manifest)

URL forms: https://...  |  file:///path  |  hf://<model|dataset>/<owner>/<repo>/<path/in/repo>
(hf:// needs `pip install huggingface_hub`; a gated repository also needs the HF_TOKEN environment variable).
Archives (.zip, .tar, .tar.gz, .tgz, .rar) are extracted to "extract_to" when the entry has one;
.rar needs bsdtar, unrar or 7z on the PATH.
Only standard-library modules are needed (huggingface_hub is optional).
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "tools" / "data_sources.json"
ARCHIVES = (".zip", ".tar", ".tar.gz", ".tgz", ".rar")


def load_manifest(path=MANIFEST):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return {s["name"]: s for s in data["sources"]}


def sha256_of(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def is_archive(path):
    name = str(path).lower()
    return any(name.endswith(ext) for ext in ARCHIVES)


def status(src, root=ROOT):
    """'missing' | 'present' | 'hash OK' | 'hash MISMATCH' | 'extracted'."""
    dest = root / src["dest"]
    extract_to = root / src["extract_to"] if src.get("extract_to") else None
    if dest.is_dir():
        return "present" if any(dest.iterdir()) else "missing"
    if not dest.exists():
        return "extracted" if extract_to and extract_to.exists() and any(extract_to.iterdir()) else "missing"
    if not src.get("sha256"):
        return "present"
    return "hash OK" if sha256_of(dest) == src["sha256"].lower() else "hash MISMATCH"


def _fetch_http(url, out):
    req = urllib.request.Request(url, headers={"User-Agent": "finsightai-download/1.0"})
    with urllib.request.urlopen(req) as r, open(out, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            block = r.read(1 << 20)
            if not block:
                break
            f.write(block)
            done += len(block)
            if total:
                print(f"\r  {done / 1e6:7.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    if total:
        print()


def _fetch_hf(url, out):
    # hf://<model|dataset>/<owner>/<repo>/<path/in/repo>
    parts = url[len("hf://"):].split("/")
    if len(parts) < 4 or parts[0] not in ("model", "dataset"):
        raise ValueError(f"bad hf:// URL: {url}")
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as e:
        raise SystemExit("hf:// URLs need: pip install huggingface_hub") from e
    repo_type, repo_id, filename = parts[0], "/".join(parts[1:3]), "/".join(parts[3:])
    cached = hf_hub_download(repo_id=repo_id, filename=filename, repo_type=repo_type)
    shutil.copyfile(cached, out)


def fetch(url, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    if url.startswith("hf://"):
        _fetch_hf(url, out)
    elif url.startswith(("https://", "http://", "file://")):
        _fetch_http(url, out)
    else:
        raise ValueError(f"unsupported URL: {url}")


def extract(archive, target):
    target.mkdir(parents=True, exist_ok=True)
    name = archive.name.lower()
    if name.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            for m in z.namelist():                           # refuse paths that leave the target folder
                if not (target / m).resolve().is_relative_to(target.resolve()):
                    raise ValueError(f"unsafe path in archive: {m}")
            z.extractall(target)
    elif name.endswith((".tar", ".tar.gz", ".tgz")):
        with tarfile.open(archive) as t:
            for m in t.getmembers():                         # same check for tar (older Pythons lack filter=)
                if not (target / m.name).resolve().is_relative_to(target.resolve()) or m.issym() or m.islnk():
                    raise ValueError(f"unsafe entry in archive: {m.name}")
            t.extractall(target)
    elif name.endswith(".rar"):
        for tool, args in (("bsdtar", ["-xf", str(archive), "-C", str(target)]),
                           ("unrar", ["x", "-o+", str(archive), str(target) + "/"]),
                           ("7z", ["x", "-y", f"-o{target}", str(archive)])):
            if shutil.which(tool):
                subprocess.run([tool, *args], check=True)
                return
        raise SystemExit(f"{archive.name}: install bsdtar, unrar or 7z to extract .rar files, "
                         f"or extract it by hand into {target}")
    else:
        raise ValueError(f"not an archive: {archive}")


def download(src, root=ROOT, force=False):
    """Download one entry. Returns True when the file is in place (downloaded or already present)."""
    name, url = src["name"], src.get("url", "")
    if not force and status(src, root) in ("present", "hash OK", "extracted"):
        print(f"[{name}] already present: {src['dest']}")
        return True
    if not url:
        print(f"[{name}] no public download yet ({src['access']}).\n"
              f"  owner: {src.get('owner', '?')}\n  {src.get('notes', '')}\n"
              f"  put the file(s) here by hand: {src['dest']}")
        return False
    dest = root / src["dest"]
    folder_target = not is_archive(dest) and is_archive(url.split("?")[0])
    with tempfile.TemporaryDirectory() as tmp:
        tmp_file = Path(tmp) / Path(url.split("?")[0]).name
        print(f"[{name}] downloading {url}")
        fetch(url, tmp_file)
        if src.get("sha256"):
            got = sha256_of(tmp_file)
            if got != src["sha256"].lower():
                raise SystemExit(f"[{name}] SHA-256 mismatch: expected {src['sha256']}, got {got}. File not kept.")
        if folder_target:                                    # dest is a folder: unpack the archive into it
            extract(tmp_file, root / src.get("extract_to", src["dest"]))
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(tmp_file), dest)
            if src.get("extract_to") and is_archive(dest):
                extract(dest, root / src["extract_to"])
    print(f"[{name}] OK -> {src['dest']}")
    return True


def print_list(sources, root=ROOT):
    print(f"{'name':30} {'status':14} {'access':11} destination")
    for s in sources.values():
        print(f"{s['name']:30} {status(s, root):14} {s['access']:11} {s['dest']}")
    print("\nEntries without a URL are not published yet (see tools/data_sources.json).")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Download the data and model files that are not in git.")
    ap.add_argument("names", nargs="*", help="entries of tools/data_sources.json to download")
    ap.add_argument("--all", action="store_true", help="download every entry that has a URL")
    ap.add_argument("--list", action="store_true", help="show what is needed and what is present")
    ap.add_argument("--hash", action="store_true", help="print the SHA-256 of the named local files")
    ap.add_argument("--force", action="store_true", help="download again even if the file is present")
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--root", type=Path, default=ROOT, help="project folder (default: this repository)")
    a = ap.parse_args(argv)

    sources = load_manifest(a.manifest)
    unknown = [n for n in a.names if n not in sources]
    if unknown:
        ap.error(f"unknown entries: {', '.join(unknown)} (known: {', '.join(sources)})")
    if a.list or not (a.names or a.all):
        print_list(sources, a.root)
        return 0
    if a.hash:
        for n in a.names:
            p = a.root / sources[n]["dest"]
            print(f"{n}: {sha256_of(p) if p.is_file() else '(not a file: ' + str(p) + ')'}")
        return 0
    chosen = [s for s in sources.values() if s.get("url")] if a.all else [sources[n] for n in a.names]
    if a.all and not chosen:
        print("No entry has a download URL yet. Ask the team for the files; see --list.")
    ok = [download(s, a.root, a.force) for s in chosen]
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
