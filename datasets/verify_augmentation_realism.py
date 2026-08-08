"""
datasets/verify_augmentation_realism.py

Purpose
-------
Review item #9: "The model assumes synthetic augmentation resembles real
pitch detector errors. Please verify this experimentally." This script runs
both augmentation paths (augment.py's hand-designed noise, augment_real.py's
actual-detector round-trip) over the same melodies and compares their error
distributions on metrics that matter for training realism: how often note
count changes, how often octave is wrong, how often pitch class is wrong.
Large divergence is a signal augment.py's noise types need retuning.

Dependencies
------------
- backend.melody (Melody)
- backend.augment (generate_pairs)
- backend.augment_real (generate_real_pairs)

Public API
----------
- error_profile()  : list[(noisy, clean)] -> dict of aggregate error rates
- compare()         : Melody, n_samples -> dict with 'synthetic' and 'real' profiles
"""

from __future__ import annotations

from backend.augment import generate_pairs
from backend.augment_real import generate_real_pairs
from backend.melody import Melody


def error_profile(pairs: list[tuple[Melody, Melody]]) -> dict[str, float]:
    """Aggregate error-rate statistics over a list of (noisy, clean) pairs.

    Example:
        >>> from backend.config import NoteDuration
        >>> from backend.melody import Note
        >>> m = Melody([Note(0, 5, NoteDuration.QUARTER)])
        >>> profile = error_profile([(m, m)])
        >>> profile["length_change_rate"]
        0.0
    """
    if not pairs:
        return {}

    length_changed, octave_errors, pitch_errors, total_aligned = 0, 0, 0, 0
    for noisy, clean in pairs:
        if len(noisy.notes) != len(clean.notes):
            length_changed += 1
        n = min(len(noisy.notes), len(clean.notes))
        for i in range(n):
            total_aligned += 1
            if noisy.notes[i].octave != clean.notes[i].octave:
                octave_errors += 1
            if noisy.notes[i].pitch_class != clean.notes[i].pitch_class:
                pitch_errors += 1

    return {
        "length_change_rate": length_changed / len(pairs),
        "octave_error_rate": octave_errors / max(total_aligned, 1),
        "pitch_error_rate": pitch_errors / max(total_aligned, 1),
    }


def compare(melody: Melody, n_samples: int = 30) -> dict[str, dict[str, float]]:
    """Run both augmentation strategies over the same melody and return both
    error profiles side by side.

    Example:
        >>> from backend.config import NoteDuration
        >>> from backend.melody import Note
        >>> m = Melody([Note(pc % 12, 5, NoteDuration.QUARTER) for pc in range(5)], name="t")
        >>> result = compare(m, n_samples=5)
        >>> set(result.keys()) == {"synthetic", "real"}
        True
    """
    synthetic_pairs = generate_pairs(melody, n_samples=n_samples)
    real_pairs = generate_real_pairs(melody, n_samples=n_samples)
    return {"synthetic": error_profile(synthetic_pairs), "real": error_profile(real_pairs)}


def _print_comparison(profiles: dict[str, dict[str, float]]) -> None:
    metrics = list(next(iter(profiles.values())).keys())
    print(f"{'metric':<22}{'synthetic':>12}{'real':>12}{'divergence':>14}")
    for metric in metrics:
        s, r = profiles["synthetic"][metric], profiles["real"][metric]
        divergence = abs(s - r)
        flag = "  <-- large gap" if divergence > 0.25 else ""
        print(f"{metric:<22}{s:>12.2%}{r:>12.2%}{divergence:>14.2%}{flag}")


if __name__ == "__main__":
    import random

    import numpy as np

    from backend.config import NoteDuration
    from backend.melody import Note
    from backend.utils.contour import annotate_contour

    random.seed(0)
    np.random.seed(0)

    notes = [Note(pc % 12, 5, NoteDuration.QUARTER) for pc in range(8)]
    annotate_contour(notes)
    melody = Melody(notes=notes, tempo_bpm=120, name="self_test")

    profiles = compare(melody, n_samples=20)
    assert "length_change_rate" in profiles["synthetic"]
    assert "length_change_rate" in profiles["real"]

    _print_comparison(profiles)
    print("\nverify_augmentation_realism.py OK — computed comparable error profiles for both strategies")
