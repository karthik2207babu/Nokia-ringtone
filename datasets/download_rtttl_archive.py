"""
datasets/download_rtttl_archive.py

Purpose
-------
Download real-world Nokia RTTTL ringtones for EVALUATION ONLY (per spec:
"Never train directly on RTTTL strings"). Unlike Lakh/MAESTRO/NES-MDB, there
is no single canonical hosted archive, so this script reads a manifest text
file of RTTTL source URLs (one per line) rather than hardcoding one — point
`--manifest` at your own curated list of ringtone-archive URLs.

Dependencies
------------
- argparse, pathlib
- datasets.download_utils (download_file)
- backend.config (get_default_config)

Public API
----------
- DEFAULT_MANIFEST  : Path, expected location of the URL manifest
- download_manifest(): Path manifest, Path dest, dry_run -> list[Path], downloads every listed URL
- main()             : CLI entry point

CLI
---
python download_rtttl_archive.py --manifest datasets/rtttl_sources.txt --dest datasets/raw/rtttl [--dry-run]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from backend.config import get_default_config
from datasets.download_utils import download_file

DEFAULT_MANIFEST = Path(__file__).parent / "rtttl_sources.txt"


def download_manifest(manifest: Path, dest: Path, dry_run: bool = False) -> list[Path]:
    """Download every non-empty, non-comment URL line in `manifest` into `dest`.

    Example:
        >>> download_manifest(Path("sources.txt"), Path("/tmp/rtttl"), dry_run=True)  # doctest: +SKIP
    """
    dest.mkdir(parents=True, exist_ok=True)
    urls = [
        line.strip() for line in manifest.read_text().splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]

    downloaded: list[Path] = []
    for url in urls:
        target = dest / Path(url).name
        if dry_run:
            downloaded.append(target)
            continue
        downloaded.append(download_file(url, target))
    return downloaded


def main() -> None:
    dest_default = get_default_config().paths.raw_data_dir / "rtttl"
    parser = argparse.ArgumentParser(description="Download RTTTL ringtones listed in a manifest file.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--dest", type=Path, default=dest_default)
    parser.add_argument("--dry-run", action="store_true", help="Resolve paths without a network call")
    args = parser.parse_args()

    if not args.manifest.exists():
        raise FileNotFoundError(
            f"No manifest at {args.manifest}. Create one with one RTTTL-hosting URL per line."
        )
    files = download_manifest(args.manifest, args.dest, dry_run=args.dry_run)
    print(f"Downloaded {len(files)} RTTTL source file(s) to {args.dest}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        main()
    else:
        import shutil
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "sources.txt"
            manifest.write_text("# example manifest\nhttps://example.com/ringtones.txt\n")
            files = download_manifest(manifest, Path(tmp) / "rtttl", dry_run=True)
            assert len(files) == 1
            assert files[0].name == "ringtones.txt"
            shutil.rmtree(tmp, ignore_errors=True)
        print("download_rtttl_archive.py OK — manifest parsing and dry-run path resolution verified")
