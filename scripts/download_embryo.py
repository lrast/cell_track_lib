#!/usr/bin/env python3
"""Download a single embryo's train data (image Zarr store + geff tracking graph)
from the Biohub Cell Tracking During Development Kaggle competition.

The stock `kaggle` CLI (`kaggle competitions download -f <path>`) 404s on every
nested file path in this competition because it fails to URL-encode the slashes
in the file name before hitting the download endpoint. This script talks to the
same authenticated REST API directly with `requests`, percent-encoding the file
path, which correctly resolves to a signed GCS URL for each file.

Usage:
    python scripts/download_embryo.py --embryo-id 44b6_0db75fae
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.parse
from pathlib import Path

import requests
from tqdm import tqdm

COMPETITION = "biohub-cell-tracking-during-development"
API_ROOT = "https://www.kaggle.com/api/v1"
DEFAULT_EMBRYO_ID = "44b6_0db75fae"


def get_credentials() -> tuple[str, str]:
    """Read Kaggle username/key from env vars or ~/.kaggle/kaggle.json."""
    username = os.environ.get("KAGGLE_USERNAME")
    key = os.environ.get("KAGGLE_KEY")
    if username and key:
        return username, key

    config_path = Path(os.environ.get("KAGGLE_CONFIG_DIR", Path.home() / ".kaggle")) / "kaggle.json"
    if not config_path.exists():
        raise SystemExit(
            f"Kaggle credentials not found. Set KAGGLE_USERNAME/KAGGLE_KEY or place a "
            f"kaggle.json at {config_path}."
        )
    creds = json.loads(config_path.read_text())
    return creds["username"], creds["key"]


def list_competition_files(prefix: str) -> list[dict]:
    """Paginate the competition file listing, keeping only entries under `prefix`.

    The full listing (across all embryos, both splits) is lexicographically sorted,
    so once a page contains no matches after we've already seen at least one match,
    we can stop scanning early instead of paging through the whole competition.
    """
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()

    matched: list[dict] = []
    token = None
    while True:
        resp = None
        for attempt in range(6):
            try:
                resp = api.competition_list_files(COMPETITION, page_token=token, page_size=200)
                break
            except Exception:
                time.sleep(5 * (attempt + 1))
        if resp is None:
            raise RuntimeError(f"Failed to list competition files (prefix={prefix!r}) after retries.")

        page_matches = [f for f in resp.files if f.name.startswith(prefix)]
        matched.extend({"name": f.name, "size": f.total_bytes} for f in page_matches)

        token = resp.nextPageToken
        if matched and not page_matches:
            break  # past the alphabetical range for this prefix
        if not token:
            break
        time.sleep(0.5)
    return matched


def download_file(session: requests.Session, remote_name: str, dest: Path, expected_size: int | None) -> None:
    if dest.exists() and expected_size is not None and dest.stat().st_size == expected_size:
        return  # already downloaded

    encoded = urllib.parse.quote(remote_name, safe="")
    url = f"{API_ROOT}/competitions/data/download/{COMPETITION}/{encoded}"

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    with session.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(tmp_path, "wb") as fh:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                fh.write(chunk)
    tmp_path.rename(dest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embryo-id", default=DEFAULT_EMBRYO_ID, help="Embryo id, e.g. 44b6_0db75fae")
    parser.add_argument("--split", default="train", choices=["train", "test"], help="Data split")
    parser.add_argument("--out-dir", default="data", help="Local output directory")
    args = parser.parse_args()

    username, key = get_credentials()
    session = requests.Session()
    session.auth = (username, key)

    out_root = Path(args.out_dir)

    # A single prefix like "train/44b6_0db75fae." matches both the ".zarr" image
    # store and (for train) the ".geff" tracking graph in one lexicographic scan.
    prefix = f"{args.split}/{args.embryo_id}."
    print(f"Listing files under '{prefix}*'...")
    all_files = list_competition_files(prefix)
    print(f"  found {len(all_files)} files ({sum(f['size'] for f in all_files) / 1e6:.1f} MB)")

    if not all_files:
        raise SystemExit(f"No files found for embryo '{args.embryo_id}' in split '{args.split}'.")

    total_bytes = sum(f["size"] for f in all_files)
    print(f"Downloading {len(all_files)} files, {total_bytes / 1e6:.1f} MB total, to '{out_root}'...")

    for f in tqdm(all_files, unit="file"):
        dest = out_root / f["name"]
        download_file(session, f["name"], dest, f["size"])

    print("Done.")
    print(f"Image store: {out_root / args.split / (args.embryo_id + '.zarr')}")
    if args.split == "train":
        print(f"Tracks store: {out_root / args.split / (args.embryo_id + '.geff')}")


if __name__ == "__main__":
    main()
