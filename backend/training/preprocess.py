"""
training/preprocess.py

Purpose
-------
CLI entry point for the dataset-generation stage: walks a directory of raw
MIDI files (Lakh / MAESTRO / NES-MDB, already downloaded), loads each as a
canonical Melody, and writes tokenized (noisy, clean) pair shards to
datasets/processed/ via dataset_builder.

Dependencies
------------
- argparse, pathlib, logging
- backend.config (get_default_config)
- backend.utils.midi (load_melody)
- backend.dataset_builder (build_dataset)

Public API
----------
- preprocess() : Path, Path, int -> int, programmatic entry point
- main()        : CLI entry point (python -m backend.training.preprocess ...)

CLI
---
python preprocess.py --raw-dir datasets/raw/lakh --out-dir datasets/processed --samples-per-song 50
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from backend.config import get_default_config
from backend.dataset_builder import build_dataset
from backend.utils.midi import load_melody

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def preprocess(raw_dir: Path, out_dir: Path, samples_per_song: int = 50, real_fraction: float = 0.0) -> int:
    """Load every .mid/.midi file under raw_dir and build a tokenized dataset.

    Corrupt or unparsable MIDI files are skipped with a warning rather than
    crashing the whole preprocessing run. `real_fraction` mixes in real
    pitch-detector round-trip pairs alongside synthetic ones — see
    dataset_builder.build_pairs and augment_real.py.

    Example:
        >>> preprocess(Path("datasets/raw/lakh"), Path("datasets/processed"))  # doctest: +SKIP
    """
    midi_paths = sorted(list(raw_dir.rglob("*.mid")) + list(raw_dir.rglob("*.midi")))
    logger.info("Found %d MIDI files under %s", len(midi_paths), raw_dir)

    melodies = []
    for path in midi_paths:
        try:
            melodies.append(load_melody(path))
        except Exception as exc:  # noqa: BLE001 — one bad file must not kill the run
            logger.warning("Skipping %s: %s", path.name, exc)

    total_pairs = build_dataset(melodies, out_dir, n_samples=samples_per_song, real_fraction=real_fraction)
    logger.info("Wrote %d training pairs across %d melodies to %s", total_pairs, len(melodies), out_dir)
    return total_pairs


def main() -> None:
    cfg = get_default_config()
    parser = argparse.ArgumentParser(description="Build tokenized training pairs from raw MIDI.")
    parser.add_argument("--raw-dir", type=Path, default=cfg.paths.raw_data_dir / "lakh")
    parser.add_argument("--out-dir", type=Path, default=cfg.paths.processed_data_dir)
    parser.add_argument("--samples-per-song", type=int, default=50)
    parser.add_argument("--real-fraction", type=float, default=0.0,
                         help="Fraction (0-1) of pairs drawn from the real pitch-detector "
                              "round-trip (augment_real.py) instead of synthetic noise.")
    args = parser.parse_args()

    preprocess(args.raw_dir, args.out_dir, args.samples_per_song, args.real_fraction)


if __name__ == "__main__":
    import shutil
    import sys
    import tempfile

    import mido

    if len(sys.argv) > 1:
        main()
    else:
        # Self-test: synthesize a tiny raw MIDI dir and run the full function.
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir, out_dir = Path(tmp) / "raw", Path(tmp) / "processed"
            raw_dir.mkdir()

            scratch = mido.MidiFile()
            track = mido.MidiTrack()
            scratch.tracks.append(track)
            for note in (60, 64, 67):
                track.append(mido.Message("note_on", note=note, velocity=64, time=0))
                track.append(mido.Message("note_off", note=note, velocity=0, time=240))
            scratch.save(raw_dir / "song.mid")

            total = preprocess(raw_dir, out_dir, samples_per_song=5)
            assert total == 5
            assert (out_dir / "song.pt").exists()
            shutil.rmtree(out_dir, ignore_errors=True)

        print(f"preprocess.py OK — self-test wrote {total} pairs from a synthetic MIDI file")
