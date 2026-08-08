"""
datasets/download_lakh.py

Purpose
-------
Download the Lakh "Clean MIDI" subset (~17k human-labeled MIDI files) — the
primary source of ground-truth melodies for training.

Dependencies
------------
- argparse, pathlib
- datasets.download_utils (download_and_extract)
- backend.config (get_default_config)

Public API
----------
- LAKH_CLEAN_MIDI_URL : str, source URL (Colin Raffel's Lakh MIDI Dataset site)
- main()               : CLI entry point

CLI
---
python download_lakh.py --dest datasets/raw/lakh [--dry-run]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from backend.config import get_default_config
from datasets.download_utils import download_and_extract

LAKH_CLEAN_MIDI_URL = "http://hog.ee.columbia.edu/craffel/lmd/clean_midi.tar.gz"


def main() -> None:
    dest_default = get_default_config().paths.raw_data_dir / "lakh"
    parser = argparse.ArgumentParser(description="Download the Lakh Clean MIDI subset.")
    parser.add_argument("--dest", type=Path, default=dest_default)
    parser.add_argument("--dry-run", action="store_true", help="Resolve paths without a network call")
    args = parser.parse_args()

    path = download_and_extract(LAKH_CLEAN_MIDI_URL, args.dest, dry_run=args.dry_run)
    print(f"Lakh Clean MIDI ready at {args.dest} (archive: {path.name})")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        main()
    else:
        import shutil
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            out = download_and_extract(LAKH_CLEAN_MIDI_URL, Path(tmp) / "lakh", dry_run=True)
            assert out.name == "clean_midi.tar.gz"
            shutil.rmtree(tmp, ignore_errors=True)
        print("download_lakh.py OK — dry-run URL/path resolution verified")
