"""
utils/contour.py

Purpose
-------
Derive melodic contour (up/down/same) and phrase boundaries from a note
sequence. Contour preservation is what keeps a heavily compressed melody
"shaped like" the original even when exact pitches are simplified.

Dependencies
------------
- backend.melody (Note, Contour)
- backend.utils.intervals (compute_intervals)

Public API
----------
- annotate_contour()         : list[Note] -> list[Note], fills in .interval/.contour
- detect_phrase_boundaries()  : list[Note] -> list[Note], flags .is_phrase_boundary
"""

from __future__ import annotations

from backend.melody import Contour, Note
from backend.utils.intervals import compute_intervals

_REST_GAP_BEATS = 1.0  # a rest/gap of >= 1 beat starts a new phrase


def annotate_contour(notes: list[Note]) -> list[Note]:
    """Fill in `interval` and `contour` on each note based on its predecessor.

    Mutates and returns the same list for convenient chaining.

    Example:
        >>> from backend.config import NoteDuration
        >>> ns = [Note(0, 4, NoteDuration.QUARTER), Note(2, 4, NoteDuration.QUARTER)]
        >>> annotate_contour(ns)[1].contour
        <Contour.UP: 'up'>
    """
    intervals = compute_intervals(notes)
    for note, interval in zip(notes, intervals):
        note.interval = interval
        note.contour = Contour.from_interval(interval)
    return notes


def detect_phrase_boundaries(notes: list[Note], beats_per_note: list[float] | None = None) -> list[Note]:
    """Flag phrase boundaries: the first note, and any note preceded by a rest
    or a large contour direction change following a rest-like gap.

    `beats_per_note` lets callers pass real note durations in beats; when
    omitted every note is assumed to occupy one beat.

    Example:
        >>> from backend.config import NoteDuration
        >>> ns = [Note(0, 4, NoteDuration.QUARTER, is_rest=True),
        ...       Note(2, 4, NoteDuration.QUARTER)]
        >>> detect_phrase_boundaries(ns)[1].is_phrase_boundary
        True
    """
    beats = beats_per_note or [1.0] * len(notes)
    for i, note in enumerate(notes):
        if i == 0:
            note.is_phrase_boundary = True
            continue
        prev_was_rest = notes[i - 1].is_rest
        prev_gap = beats[i - 1] if prev_was_rest else 0.0
        note.is_phrase_boundary = prev_was_rest and prev_gap >= _REST_GAP_BEATS
    return notes


if __name__ == "__main__":
    from backend.config import NoteDuration

    notes = [
        Note(0, 4, NoteDuration.QUARTER),
        Note(0, 4, NoteDuration.QUARTER, is_rest=True),
        Note(7, 4, NoteDuration.QUARTER),
    ]
    annotate_contour(notes)
    detect_phrase_boundaries(notes)

    assert notes[0].is_phrase_boundary is True
    assert notes[2].is_phrase_boundary is True
    assert notes[2].contour == Contour.UP
    print("contour.py OK — phrase boundaries:",
          [n.is_phrase_boundary for n in notes])
