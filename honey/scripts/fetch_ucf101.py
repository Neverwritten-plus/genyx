"""Fetch and unpack UCF-101 for training.

Both sources are public and need no account or API key:

* full corpus (6.9 GB): a zip on the Hugging Face hub
* subset (170 MB): a smaller tarball, handy for a quick first run

Usage:
    python3 -m honey.scripts.fetch_ucf101 --subset
    python3 -m honey.scripts.fetch_ucf101 --dest honey/data/extracted
"""

from __future__ import annotations

import argparse
import shutil
import tarfile
import urllib.request
import zipfile
from pathlib import Path

FULL_URL = "https://huggingface.co/datasets/quchenyuan/UCF101-ZIP/resolve/main/UCF-101.zip"
SUBSET_URL = "https://huggingface.co/datasets/sayakpaul/ucf101-subset/resolve/main/UCF101_subset.tar.gz"


def download(url: str, target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size > 0:
        print(f"[data] already downloaded: {target}")
        return target

    print(f"[data] downloading {url}")
    with urllib.request.urlopen(url) as response, target.open("wb") as handle:
        total = int(response.headers.get("Content-Length", 0))
        read = 0
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            handle.write(chunk)
            read += len(chunk)
            if total:
                percent = read * 100 / total
                print(f"\r[data] {percent:5.1f}% ({read >> 20} MB)", end="", flush=True)
    print()
    return target


def extract_archive(archive: Path, destination: Path) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    print(f"[data] extracting {archive.name} -> {destination}")
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as handle:
            handle.extractall(destination)
    else:
        with tarfile.open(archive) as handle:
            handle.extractall(destination)
    return destination


def find_dataset_root(destination: Path) -> Path | None:
    """Locate the directory that class folders should be counted from.

    The full archive unpacks to `UCF-101/<Class>/*.avi`. The subset unpacks to
    `UCF101_subset/{train,test,val}/<Class>/*.avi`, where the training split is
    the directory the loader wants.
    """

    candidates = [destination, *sorted(destination.glob("*"))]

    for candidate in candidates:
        if not candidate.is_dir():
            continue
        classes = [child for child in candidate.iterdir() if child.is_dir()]
        if not classes:
            continue
        has_videos = any(
            child.suffix == ".avi" for child in list(classes[0].iterdir())[:20]
        )
        if has_videos and len(classes) > 10:
            return candidate

    # The subset layout: a split directory that holds the class folders.
    for candidate in candidates:
        if not candidate.is_dir():
            continue
        for split in ("train",):
            split_dir = candidate / split
            if not split_dir.is_dir():
                continue
            classes = [child for child in split_dir.iterdir() if child.is_dir()]
            if len(classes) > 10 and any(
                child.suffix == ".avi" for child in list(classes[0].iterdir())[:20]
            ):
                return split_dir
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Download UCF-101 for HONEY training")
    parser.add_argument("--subset", action="store_true", help="fetch the small subset instead")
    parser.add_argument("--dest", default="honey/data/extracted", help="where to unpack")
    parser.add_argument("--keep-archive", action="store_true")
    args = parser.parse_args()

    url = SUBSET_URL if args.subset else FULL_URL
    suffix = ".tar.gz" if args.subset else ".zip"
    archive_name = "UCF101_subset.tar.gz" if args.subset else "UCF-101.zip"

    destination = Path(args.dest)
    archive = Path("honey/data") / archive_name
    pre_existing = archive.exists()
    download(url, archive)
    extract_archive(archive, destination)

    if not args.keep_archive and not pre_existing:
        archive.unlink(missing_ok=True)
        print(f"[data] removed {archive}")

    root = find_dataset_root(destination)
    if root is None:
        print("[data] WARNING: could not find the class folders; check the archive layout")
        return
    classes = sorted(child.name for child in root.iterdir() if child.is_dir())
    videos = sum(1 for child in root.iterdir() if child.is_dir() for _ in child.glob("*.avi"))
    print(f"[data] ready: {root} with {len(classes)} classes and {videos} videos")
    print(f"[data] train with: --train-dir {root}")


if __name__ == "__main__":
    main()
