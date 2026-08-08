"""
datasets/download_nes.py

Purpose
-------
Download the NES Music Database (simple, monophonic chiptune melodies
transcribed from NES game soundtracks) — the closest existing analogue to
Nokia hardware's melodic simplicity, useful as a stylistic prior.

Dependencies
------------
- argparse, pathlib
- datasets.download_utils (download_and_extract)
- backend.config (get_default_config)

Public API
----------
- NESMDB_MIDI_URL : str, source URL (nesmdb project hosting)
- main()           : CLI entry point

CLI
---
python download_nes.py --dest datasets/raw/nesmdb [--dry-run]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from backend.config import get_default_config
from datasets.download_utils import download_and_extract

NESMDB_MIDI_URL = "http://deepyeti.ucsd.edu/cdonahue/nesmdb/nesmdb_midi.tar.gz"


def main() -> None:
    dest_default = get_default_config().paths.raw_data_dir / "nesmdb"
    parser = argparse.ArgumentParser(description="Download the NES Music Database (MIDI).")
    parser.add_argument("--dest", type=Path, default=dest_default)
    parser.add_argument("--dry-run", action="store_true", help="Resolve paths without a network call")
    args = parser.parse_args()

    path = download_and_extract(NESMDB_MIDI_URL, args.dest, dry_run=args.dry_run)
    print(f"NES-MDB MIDI ready at {args.dest} (archive: {path.name})")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        main()
    else:
        import shutil
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            out = download_and_extract(NESMDB_MIDI_URL, Path(tmp) / "nesmdb", dry_run=True)
            assert out.name == "nesmdb_midi.tar.gz"
            shutil.rmtree(tmp, ignore_errors=True)
        print("download_nes.py OK — dry-run URL/path resolution verified")
