"""
datasets/download_maestro.py

Purpose
-------
Download MAESTRO v3.0.0 (high-quality piano performance MIDI) — used as a
secondary source of ground-truth melodic phrases extracted from full
performances.

Dependencies
------------
- argparse, pathlib
- datasets.download_utils (download_and_extract)
- backend.config (get_default_config)

Public API
----------
- MAESTRO_MIDI_URL : str, source URL (Google Magenta hosting)
- main()            : CLI entry point

CLI
---
python download_maestro.py --dest datasets/raw/maestro [--dry-run]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from backend.config import get_default_config
from datasets.download_utils import download_and_extract

MAESTRO_MIDI_URL = "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0-midi.zip"


def main() -> None:
    dest_default = get_default_config().paths.raw_data_dir / "maestro"
    parser = argparse.ArgumentParser(description="Download the MAESTRO v3.0.0 MIDI dataset.")
    parser.add_argument("--dest", type=Path, default=dest_default)
    parser.add_argument("--dry-run", action="store_true", help="Resolve paths without a network call")
    args = parser.parse_args()

    path = download_and_extract(MAESTRO_MIDI_URL, args.dest, dry_run=args.dry_run)
    print(f"MAESTRO MIDI ready at {args.dest} (archive: {path.name})")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        main()
    else:
        import shutil
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            out = download_and_extract(MAESTRO_MIDI_URL, Path(tmp) / "maestro", dry_run=True)
            assert out.name == "maestro-v3.0.0-midi.zip"
            shutil.rmtree(tmp, ignore_errors=True)
        print("download_maestro.py OK — dry-run URL/path resolution verified")
