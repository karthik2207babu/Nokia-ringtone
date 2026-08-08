"""
tests/test_music_utils.py

Purpose
-------
Pytest coverage for the pure music-theory layer (intervals, contour,
quantization) and the deterministic RTTTL converter — the modules where a
silent regression would corrupt every melody downstream.

Dependencies
------------
- pytest
- backend.config, backend.melody
- backend.utils.intervals, backend.utils.contour, backend.utils.quantization
- backend.converter

Public API
----------
None — this is a test module, run via `pytest tests/`.
"""

from __future__ import annotations

from backend.config import NokiaConstraints, NoteDuration
from backend.converter import melody_to_rtttl, rtttl_to_melody
from backend.melody import Contour, Melody, Note
from backend.utils.contour import annotate_contour, detect_phrase_boundaries
from backend.utils.intervals import compute_intervals
from backend.utils.quantization import duration_to_seconds, quantize_duration, quantize_octave


def _notes(pitch_classes: list[int]) -> list[Note]:
    return [Note(pc, 5, NoteDuration.QUARTER) for pc in pitch_classes]


class TestIntervals:
    def test_first_note_has_zero_interval(self):
        assert compute_intervals(_notes([0, 4, 7]))[0] == 0

    def test_ascending_interval_is_positive(self):
        assert compute_intervals(_notes([0, 4]))[1] == 4

    def test_descending_interval_is_negative(self):
        assert compute_intervals(_notes([7, 0]))[1] == -7

    def test_rest_does_not_break_next_interval(self):
        notes = _notes([0, 0, 4])
        notes[1].is_rest = True
        intervals = compute_intervals(notes)
        assert intervals[2] == 4  # measured from note 0 (C), skipping the rest


class TestContour:
    def test_up_down_same_classification(self):
        notes = _notes([0, 4, 2, 2])
        annotate_contour(notes)
        assert [n.contour for n in notes[1:]] == [Contour.UP, Contour.DOWN, Contour.SAME]

    def test_first_note_is_always_a_phrase_boundary(self):
        notes = _notes([0, 4])
        assert detect_phrase_boundaries(notes)[0].is_phrase_boundary

    def test_note_after_rest_is_a_phrase_boundary(self):
        notes = _notes([0, 0, 4])
        notes[1].is_rest = True
        detect_phrase_boundaries(notes)
        assert notes[2].is_phrase_boundary


class TestQuantization:
    def test_quantize_duration_snaps_to_nearest_legal_value(self):
        assert quantize_duration(0.48, tempo_bpm=120) == NoteDuration.QUARTER

    def test_duration_to_seconds_is_inverse_of_quantize(self):
        seconds = duration_to_seconds(NoteDuration.EIGHTH, tempo_bpm=120)
        assert quantize_duration(seconds, tempo_bpm=120) == NoteDuration.EIGHTH

    def test_quantize_octave_clamps_below_range(self):
        assert quantize_octave(1) == NokiaConstraints().min_octave

    def test_quantize_octave_clamps_above_range(self):
        assert quantize_octave(12) == NokiaConstraints().max_octave

    def test_quantize_octave_leaves_valid_octave_unchanged(self):
        assert quantize_octave(6) == 6


class TestConverter:
    def test_roundtrip_preserves_pitch_sequence(self):
        original = Melody(notes=_notes([0, 4, 7, 11]), tempo_bpm=125, name="RoundTrip")
        rtttl = melody_to_rtttl(original)
        restored = rtttl_to_melody(rtttl)
        assert [n.pitch_class for n in restored.notes] == [0, 4, 7, 11]

    def test_roundtrip_preserves_tempo(self):
        original = Melody(notes=_notes([0]), tempo_bpm=180, name="Tempo")
        restored = rtttl_to_melody(melody_to_rtttl(original))
        assert restored.tempo_bpm == 180

    def test_rest_survives_roundtrip(self):
        notes = _notes([0, 0])
        notes[1].is_rest = True
        original = Melody(notes=notes, tempo_bpm=120, name="Rest")
        restored = rtttl_to_melody(melody_to_rtttl(original))
        assert restored.notes[1].is_rest is True

    def test_output_name_is_truncated_to_ten_chars(self):
        original = Melody(notes=_notes([0]), tempo_bpm=120, name="WayTooLongASongName")
        rtttl = melody_to_rtttl(original)
        assert rtttl.split(":")[0] == "WayTooLong"
