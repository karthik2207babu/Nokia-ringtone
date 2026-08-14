"""
training/preprocess.py

Purpose
-------
CLI entry point for the dataset-generation stage: walks a directory of raw
MIDI files (Lakh / MAESTRO / NES-MDB, already downloaded), loads each as a
canonical Melody, and writes tokenized (noisy, clean) pair shards to
datasets/processed/ via dataset_builder. Runs across a process pool since
this stage is pure CPU/disk work — a GPU sits idle for it regardless of
what's available, so parallelizing across CPU cores is what actually speeds
it up (default: one worker per core).

Dependencies
------------
- argparse, logging, os, pathlib
- concurrent.futures (ProcessPoolExecutor)
- backend.config (get_default_config)
- backend.utils.midi (load_melody)
- backend.dataset_builder (build_pairs, save_pairs)

Public API
----------
- preprocess() : Path, Path, int, float, int -> int, programmatic entry point
- main()        : CLI entry point (python -m backend.training.preprocess ...)

CLI
---
python preprocess.py --raw-dir datasets/raw/lakh --out-dir datasets/processed --samples-per-song 50 --workers 8
"""

from __future__ import annotations

import argparse
import logging
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from backend.config import get_default_config
from backend.dataset_builder import build_pairs, save_pairs
from backend.utils.midi import load_melody

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def _process_one(args: tuple[Path, Path, int, float]) -> tuple[str, int]:
    """Worker unit: load one MIDI file, build its training pairs, save its
    shard — entirely self-contained so only a (name, pair_count) tuple needs
    to cross the process boundary, not the melody/tensor data itself. Must
    stay a top-level function so ProcessPoolExecutor can pickle it.
    """
    path, out_dir, samples_per_song, real_fraction = args
    try:
        melody = load_melody(path)
        pairs = build_pairs(melody, n_samples=samples_per_song, real_fraction=real_fraction)
        save_pairs(pairs, out_dir / f"{melody.name or path.stem}.pt")
        return melody.name or path.stem, len(pairs)
    except Exception as exc:  # noqa: BLE001 — one bad file must not kill the run
        return f"SKIP:{path.name}: {exc}", 0


def preprocess(raw_dir: Path, out_dir: Path, samples_per_song: int = 50,
                real_fraction: float = 0.0, workers: int | None = None) -> int:
    """Load every .mid/.midi file under raw_dir and build a tokenized dataset,
    parallelized across `workers` processes (default: os.cpu_count()).

    Corrupt or unparsable MIDI files are skipped with a warning rather than
    crashing the whole preprocessing run.

    Example:
        >>> preprocess(Path("datasets/raw/lakh"), Path("datasets/processed"))  # doctest: +SKIP
    """
    midi_paths = sorted(list(raw_dir.rglob("*.mid")) + list(raw_dir.rglob("*.midi")))
    n_workers = workers or os.cpu_count() or 1
    logger.info("Found %d MIDI files under %s — using %d worker processes", len(midi_paths), raw_dir, n_workers)

    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(path, out_dir, samples_per_song, real_fraction) for path in midi_paths]

    total_pairs, processed, skipped = 0, 0, 0
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        for i, (name, n_pairs) in enumerate(executor.map(_process_one, tasks, chunksize=16), start=1):
            if name.startswith("SKIP:"):
                logger.warning(name[5:])
                skipped += 1
            else:
                total_pairs += n_pairs
                processed += 1
            if i % 1000 == 0:
                logger.info("  ...%d/%d files done (%d pairs so far)", i, len(midi_paths), total_pairs)

    logger.info("Wrote %d training pairs across %d melodies (%d skipped) to %s",
                total_pairs, processed, skipped, out_dir)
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
    parser.add_argument("--workers", type=int, default=None,
                         help="Worker processes (default: os.cpu_count()). This stage is "
                              "CPU-bound — a GPU does not help here.")
    args = parser.parse_args()

    preprocess(args.raw_dir, args.out_dir, args.samples_per_song, args.real_fraction, args.workers)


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