"""
tests/test_tokenizer_and_augment.py

Purpose
-------
Pytest coverage for the tokenizer (encode/decode must be a true inverse pair,
since a silent asymmetry would corrupt every training example) and the
augmentation module (every noise type must run without crashing and produce
a still-valid Melody).

Dependencies
------------
- pytest
- backend.config, backend.melody
- backend.tokenizer, backend.augment

Public API
----------
None — this is a test module, run via `pytest tests/`.
"""

from __future__ import annotations

import random

import pytest

from backend.augment import NoiseType, apply_noise, generate_pairs
from backend.config import NoteDuration
from backend.melody import Melody, Note
from backend.tokenizer import decode_melody, encode_melody
from backend.utils.contour import annotate_contour


def _sample_melody(n_notes: int = 6) -> Melody:
    notes = [Note(pc % 12, 5, NoteDuration.QUARTER) for pc in range(n_notes)]
    annotate_contour(notes)
    return Melody(notes=notes, tempo_bpm=120, name="fixture")


class TestTokenizerRoundtrip:
    def test_pitch_classes_survive_roundtrip(self):
        melody = _sample_melody()
        restored = decode_melody(encode_melody(melody), tempo_bpm=melody.tempo_bpm)
        assert [n.pitch_class for n in restored.notes] == [n.pitch_class for n in melody.notes]

    def test_durations_survive_roundtrip(self):
        melody = _sample_melody()
        restored = decode_melody(encode_melody(melody), tempo_bpm=melody.tempo_bpm)
        assert [n.duration for n in restored.notes] == [n.duration for n in melody.notes]

    def test_rest_flag_survives_roundtrip(self):
        melody = _sample_melody()
        melody.notes[2].is_rest = True
        restored = decode_melody(encode_melody(melody), tempo_bpm=melody.tempo_bpm)
        assert restored.notes[2].is_rest is True

    def test_encoded_length_matches_note_count(self):
        melody = _sample_melody(n_notes=9)
        assert len(encode_melody(melody)) == 9


class TestAugmentation:
    @pytest.mark.parametrize("noise_type", list(NoiseType))
    def test_every_noise_type_produces_a_valid_melody(self, noise_type):
        random.seed(0)
        melody = _sample_melody()
        noisy = apply_noise(melody, noise_type)
        assert isinstance(noisy, Melody)
        assert len(noisy.notes) >= 1

    def test_original_melody_is_not_mutated(self):
        melody = _sample_melody()
        original_pitches = [n.pitch_class for n in melody.notes]
        apply_noise(melody, NoiseType.PITCH_DETECTOR_MISTAKE)
        assert [n.pitch_class for n in melody.notes] == original_pitches

    def test_generate_pairs_returns_requested_count(self):
        melody = _sample_melody()
        pairs = generate_pairs(melody, n_samples=15)
        assert len(pairs) == 15

    def test_clean_side_of_every_pair_matches_original(self):
        melody = _sample_melody()
        pairs = generate_pairs(melody, n_samples=5)
        for _, clean in pairs:
            assert [n.pitch_class for n in clean.notes] == [n.pitch_class for n in melody.notes]
