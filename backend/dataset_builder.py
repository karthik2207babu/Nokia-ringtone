"""
dataset_builder.py

Purpose
-------
Orchestrates the "Dataset Generation" pipeline stage: takes ground-truth
Melodies (already loaded from Lakh/MAESTRO/NES-MDB via utils.midi), runs each
through augment.generate_pairs, tokenizes both sides, and serializes the
result to a single tensor file per source melody under datasets/processed/.

Dependencies
------------
- torch
- pathlib
- backend.melody (Melody)
- backend.augment (generate_pairs)
- backend.tokenizer (encode_melody)

Public API
----------
- TrainingPair       : dataclass, one tokenized (noisy, clean) example
- build_pairs()       : Melody -> list[TrainingPair]
- save_pairs()        : list[TrainingPair], Path -> None, writes one .pt shard
- build_dataset()     : list[Melody], out_dir -> int, full stage, returns pair count
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from backend.augment import generate_pairs
from backend.augment_real import generate_real_pairs
from backend.melody import Melody
from backend.tokenizer import EncodedMelody, encode_melody


@dataclass
class TrainingPair:
    """One tokenized (noisy input, clean target) training example."""
    noisy: EncodedMelody
    clean: EncodedMelody
    source_name: str


def build_pairs(melody: Melody, n_samples: int = 50, n_noise_types: int = 3,
                 real_fraction: float = 0.0) -> list[TrainingPair]:
    """Generate and tokenize `n_samples` training pairs from one ground-truth melody.

    `real_fraction` (0.0-1.0) controls the synthetic/real-detector mix per
    review item #5: that fraction of pairs come from augment_real.py's
    actual-detector round-trip instead of augment.py's hand-designed noise.
    Defaults to 0.0 (fully synthetic) for backward compatibility and speed —
    real-detector pairs cost an audio synthesis + pitch-detection pass each.

    Example:
        >>> from backend.config import NoteDuration
        >>> from backend.melody import Note
        >>> m = Melody([Note(0, 5, NoteDuration.QUARTER), Note(4, 5, NoteDuration.QUARTER)], name="t")
        >>> len(build_pairs(m, n_samples=5))
        5
    """
    n_real = round(n_samples * real_fraction)
    n_synthetic = n_samples - n_real

    raw_pairs = generate_pairs(melody, n_samples=n_synthetic, n_types=n_noise_types)
    if n_real > 0:
        raw_pairs += generate_real_pairs(melody, n_samples=n_real)

    return [
        TrainingPair(noisy=encode_melody(noisy), clean=encode_melody(clean), source_name=melody.name)
        for noisy, clean in raw_pairs
    ]


def save_pairs(pairs: list[TrainingPair], out_path: Path) -> None:
    """Serialize a list of TrainingPairs to a single torch shard file.

    Example:
        >>> save_pairs([], Path("/tmp/empty_shard.pt"))  # doctest: +SKIP
    """
    payload = [
        {
            "noisy": {f: getattr(p.noisy, f) for f in ("pitch_class", "duration", "octave",
                                                         "contour", "beat_position", "confidence")},
            "clean": {f: getattr(p.clean, f) for f in ("pitch_class", "duration", "octave",
                                                         "contour", "beat_position", "confidence")},
            "source_name": p.source_name,
        }
        for p in pairs
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)


def build_dataset(melodies: list[Melody], out_dir: Path, n_samples: int = 50,
                   real_fraction: float = 0.0) -> int:
    """Full dataset-generation stage: every melody -> its own shard file.
    Returns the total number of training pairs written.

    Example:
        >>> from backend.config import NoteDuration
        >>> from backend.melody import Note
        >>> ms = [Melody([Note(0, 5, NoteDuration.QUARTER)], name="a")]
        >>> build_dataset(ms, Path("/tmp/self_test_ds"), n_samples=3)
        3
    """
    total = 0
    for melody in melodies:
        pairs = build_pairs(melody, n_samples=n_samples, real_fraction=real_fraction)
        save_pairs(pairs, out_dir / f"{melody.name or 'unnamed'}.pt")
        total += len(pairs)
    return total


if __name__ == "__main__":
    import shutil
    import tempfile

    from backend.config import NoteDuration
    from backend.melody import Note
    from backend.utils.contour import annotate_contour

    notes = [Note(pc % 12, 5, NoteDuration.QUARTER) for pc in range(6)]
    annotate_contour(notes)
    melody = Melody(notes=notes, tempo_bpm=120, name="self_test_song")

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp) / "processed"
        total = build_dataset([melody], out_dir, n_samples=10)
        shard_path = out_dir / "self_test_song.pt"

        assert total == 10
        assert shard_path.exists()
        loaded = torch.load(shard_path, weights_only=False)
        assert len(loaded) == 10
        assert loaded[0]["source_name"] == "self_test_song"

        # real_fraction mixing: half the pairs should come from the real-detector path
        mixed_total = build_dataset([melody], Path(tmp) / "mixed", n_samples=6, real_fraction=0.5)
        assert mixed_total == 6
        shutil.rmtree(out_dir, ignore_errors=True)

    print(f"dataset_builder.py OK — wrote {total} pairs, "
          f"shard keys={list(loaded[0].keys())}")
