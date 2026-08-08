"""
augment.py

Purpose
-------
Synthesize (noisy, clean) training pairs from a single ground-truth melody by
simulating the mistakes a real audio pipeline makes: octave errors, missed
onsets, duplicated notes, timing jitter, tempo drift, and so on. This is what
lets the model learn "melody compression" without ever seeing paired
human-corrected data.

Dependencies
------------
- random
- copy
- backend.config (NoteDuration)
- backend.melody (Melody, Note)
- backend.utils.contour (annotate_contour, detect_phrase_boundaries)

Public API
----------
- NoiseType         : Enum of the ten supported corruption types
- apply_noise()      : Melody, NoiseType -> Melody, applies one corruption
- generate_noisy()   : Melody, n_types -> Melody, applies a random combination
- generate_pairs()   : Melody, n_samples -> list[(noisy, clean)] training pairs
"""

from __future__ import annotations

import copy
import random
from enum import Enum, auto

from backend.config import NoteDuration
from backend.melody import Melody, Note
from backend.utils.contour import annotate_contour, detect_phrase_boundaries

_DURATIONS = list(NoteDuration)


class NoiseType(Enum):
    OCTAVE_SHIFT = auto()
    MISSING_NOTE = auto()
    DUPLICATED_NOTE = auto()
    DURATION_JITTER = auto()
    TEMPO_SCALING = auto()
    PITCH_DETECTOR_MISTAKE = auto()
    RANDOM_REST = auto()
    TIMING_SHIFT = auto()
    NOTE_SPLIT = auto()
    NOTE_MERGE = auto()


def _octave_shift(notes: list[Note]) -> list[Note]:
    if not notes:
        return notes
    i = random.randrange(len(notes))
    notes[i].octave += random.choice([-1, 1])
    return notes


def _missing_note(notes: list[Note]) -> list[Note]:
    if len(notes) <= 2:
        return notes
    i = random.randrange(len(notes))
    return notes[:i] + notes[i + 1:]


def _duplicated_note(notes: list[Note]) -> list[Note]:
    if not notes:
        return notes
    i = random.randrange(len(notes))
    return notes[:i] + [copy.deepcopy(notes[i])] + notes[i:]


def _duration_jitter(notes: list[Note]) -> list[Note]:
    if not notes:
        return notes
    i = random.randrange(len(notes))
    idx = _DURATIONS.index(notes[i].duration)
    step = random.choice([-1, 1])
    notes[i].duration = _DURATIONS[max(0, min(len(_DURATIONS) - 1, idx + step))]
    return notes


def _pitch_detector_mistake(notes: list[Note]) -> list[Note]:
    if not notes:
        return notes
    i = random.randrange(len(notes))
    notes[i].pitch_class = (notes[i].pitch_class + random.choice([-1, 1])) % 12
    return notes


def _random_rest(notes: list[Note]) -> list[Note]:
    if not notes:
        return notes
    i = random.randrange(len(notes))
    notes[i].is_rest = True
    return notes


def _timing_shift(notes: list[Note]) -> list[Note]:
    for note in notes:
        note.beat_position = max(0.0, note.beat_position + random.uniform(-0.1, 0.1))
    return notes


def _note_split(notes: list[Note]) -> list[Note]:
    if not notes:
        return notes
    i = random.randrange(len(notes))
    idx = _DURATIONS.index(notes[i].duration)
    if idx == len(_DURATIONS) - 1:
        return notes
    shorter = _DURATIONS[idx + 1]
    half = copy.deepcopy(notes[i])
    half.duration = shorter
    notes[i].duration = shorter
    return notes[:i] + [notes[i], half] + notes[i + 1:]


def _note_merge(notes: list[Note]) -> list[Note]:
    if len(notes) <= 2:
        return notes
    i = random.randrange(len(notes) - 1)
    if notes[i].pitch_class != notes[i + 1].pitch_class:
        return notes
    idx_a, idx_b = _DURATIONS.index(notes[i].duration), _DURATIONS.index(notes[i + 1].duration)
    merged_idx = max(0, min(idx_a, idx_b) - 1)
    notes[i].duration = _DURATIONS[merged_idx]
    return notes[:i + 1] + notes[i + 2:]


_NOISE_FUNCS = {
    NoiseType.OCTAVE_SHIFT: _octave_shift,
    NoiseType.MISSING_NOTE: _missing_note,
    NoiseType.DUPLICATED_NOTE: _duplicated_note,
    NoiseType.DURATION_JITTER: _duration_jitter,
    NoiseType.PITCH_DETECTOR_MISTAKE: _pitch_detector_mistake,
    NoiseType.RANDOM_REST: _random_rest,
    NoiseType.TIMING_SHIFT: _timing_shift,
    NoiseType.NOTE_SPLIT: _note_split,
    NoiseType.NOTE_MERGE: _note_merge,
}


def apply_noise(melody: Melody, noise_type: NoiseType) -> Melody:
    """Apply a single named corruption to a copy of the melody.

    Example:
        >>> from backend.config import NoteDuration
        >>> m = Melody([Note(0, 5, NoteDuration.QUARTER), Note(4, 5, NoteDuration.QUARTER)])
        >>> noisy = apply_noise(m, NoiseType.OCTAVE_SHIFT)
        >>> len(noisy.notes)
        2
    """
    noisy = copy.deepcopy(melody)
    if noise_type is NoiseType.TEMPO_SCALING:
        noisy.tempo_bpm = max(25, round(noisy.tempo_bpm * random.uniform(0.85, 1.15)))
        return noisy
    noisy.notes = _NOISE_FUNCS[noise_type](noisy.notes)
    return noisy


def generate_noisy(melody: Melody, n_types: int = 3) -> Melody:
    """Apply a random combination of `n_types` distinct noise types in sequence.

    Example:
        >>> from backend.config import NoteDuration
        >>> m = Melody([Note(i % 12, 5, NoteDuration.QUARTER) for i in range(8)])
        >>> noisy = generate_noisy(m, n_types=2)
        >>> isinstance(noisy, Melody)
        True
    """
    noisy = copy.deepcopy(melody)
    for noise_type in random.sample(list(NoiseType), k=min(n_types, len(NoiseType))):
        noisy = apply_noise(noisy, noise_type)
    if noisy.notes:
        annotate_contour(noisy.notes)
        detect_phrase_boundaries(noisy.notes)
    return noisy


def generate_pairs(melody: Melody, n_samples: int = 50, n_types: int = 3) -> list[tuple[Melody, Melody]]:
    """Generate `n_samples` (noisy, clean) training pairs from one ground-truth
    melody, per the spec's 50-100 augmented samples per melody.

    Example:
        >>> from backend.config import NoteDuration
        >>> m = Melody([Note(0, 5, NoteDuration.QUARTER), Note(4, 5, NoteDuration.QUARTER)])
        >>> pairs = generate_pairs(m, n_samples=5)
        >>> len(pairs)
        5
    """
    return [(generate_noisy(melody, n_types), copy.deepcopy(melody)) for _ in range(n_samples)]


if __name__ == "__main__":
    random.seed(42)
    clean = Melody(
        notes=[Note(pc % 12, 5, NoteDuration.QUARTER) for pc in range(8)],
        tempo_bpm=120,
        name="self_test",
    )
    annotate_contour(clean.notes)

    pairs = generate_pairs(clean, n_samples=20, n_types=3)
    assert len(pairs) == 20
    assert all(isinstance(noisy, Melody) and isinstance(target, Melody) for noisy, target in pairs)
    assert any(len(noisy.notes) != len(clean.notes) for noisy, _ in pairs), \
        "expected at least one length-changing noise type to fire across 20 samples"

    lengths = [len(noisy.notes) for noisy, _ in pairs]
    print(f"augment.py OK — generated {len(pairs)} pairs, "
          f"noisy lengths range {min(lengths)}-{max(lengths)} (clean={len(clean.notes)})")
