"""
utils/intervals.py

Purpose
-------
Compute and manipulate signed semitone intervals between consecutive notes.
Interval preservation (not absolute pitch preservation) is what makes a
compressed Nokia melody still sound like the original song.

Dependencies
------------
- backend.melody (Note)

Public API
----------
- compute_intervals()     : list[Note] -> list[int], signed semitone deltas
- apply_interval_shift()  : transpose a whole interval sequence by N semitones
- interval_to_semitone_class(): fold an interval into an octave-agnostic 0-11 class
"""

from __future__ import annotations

from backend.melody import Note


def compute_intervals(notes: list[Note]) -> list[int]:
    """Compute the signed semitone interval from each note to the previous one.

    The first note has interval 0 (no predecessor). Rests are skipped when
    finding "the previous note" so a rest doesn't zero out the next interval.

    Example:
        >>> from backend.config import NoteDuration
        >>> ns = [Note(0, 4, NoteDuration.QUARTER), Note(4, 4, NoteDuration.QUARTER)]
        >>> compute_intervals(ns)
        [0, 4]
    """
    intervals: list[int] = []
    last_pitch: int | None = None
    for note in notes:
        if note.is_rest:
            intervals.append(0)
            continue
        intervals.append(0 if last_pitch is None else note.midi - last_pitch)
        last_pitch = note.midi
    return intervals


def apply_interval_shift(intervals: list[int], semitones: int) -> list[int]:
    """Shift only the first interval of a sequence, transposing everything after
    it by `semitones` relative to where it would otherwise land.

    Example:
        >>> apply_interval_shift([0, 4, -2], 12)
        [12, 4, -2]
    """
    if not intervals:
        return []
    return [intervals[0] + semitones] + list(intervals[1:])


def interval_to_semitone_class(interval: int) -> int:
    """Fold a (possibly multi-octave) interval into a 0-11 pitch-class delta.

    Example:
        >>> interval_to_semitone_class(-5)
        7
    """
    return interval % 12


if __name__ == "__main__":
    from backend.config import NoteDuration

    notes = [
        Note(0, 4, NoteDuration.QUARTER),
        Note(4, 4, NoteDuration.QUARTER),
        Note(2, 4, NoteDuration.QUARTER),
    ]
    ivs = compute_intervals(notes)
    assert ivs == [0, 4, -2]
    assert apply_interval_shift(ivs, 12) == [12, 4, -2]
    assert interval_to_semitone_class(-5) == 7
    print(f"intervals.py OK — {ivs}")
