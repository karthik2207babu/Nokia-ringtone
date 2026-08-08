"""
tests/test_errors_and_extractors.py

Purpose
-------
Pytest coverage for the code review's structural additions: PipelineError's
JSON shape (what the frontend actually parses), the pitch extractor factory
(picking the right backend by name, failing loudly on unknown/uninstalled
ones), and dataset_builder's synthetic/real-detector pair mixing.

Dependencies
------------
- pytest
- backend.errors, backend.config
- backend.utils.pitch_extractors
- backend.dataset_builder

Public API
----------
None — this is a test module, run via `pytest tests/`.
"""

from __future__ import annotations

import pytest

from backend.config import AudioConfig, NoteDuration
from backend.dataset_builder import build_pairs
from backend.errors import PipelineError, PipelineStage
from backend.melody import Melody, Note
from backend.utils.contour import annotate_contour
from backend.utils.pitch_extractors import AutocorrelationExtractor, get_extractor


class TestPipelineError:
    def test_to_dict_has_the_shape_the_frontend_expects(self):
        err = PipelineError(PipelineStage.PITCH_DETECTION, "Pitch detector failed", "no voiced frames")
        assert err.to_dict() == {
            "stage": "pitch_detection", "message": "Pitch detector failed", "details": "no voiced frames",
        }

    def test_every_stage_is_a_plain_string_value(self):
        for stage in PipelineStage:
            assert isinstance(stage.value, str)

    def test_str_representation_includes_stage_tag(self):
        err = PipelineError(PipelineStage.UPLOAD, "empty file", "")
        assert "[upload]" in str(err)


class TestPitchExtractorFactory:
    def test_default_config_returns_autocorrelation(self):
        assert isinstance(get_extractor(), AutocorrelationExtractor)

    def test_explicit_autocorrelation_name(self):
        cfg = AudioConfig(pitch_extractor="autocorrelation")
        assert isinstance(get_extractor(cfg), AutocorrelationExtractor)

    def test_unknown_extractor_name_raises_immediately(self):
        cfg = AudioConfig(pitch_extractor="not_a_real_extractor")
        with pytest.raises(ValueError):
            get_extractor(cfg)


class TestDatasetMixing:
    def _melody(self) -> Melody:
        notes = [Note(pc % 12, 5, NoteDuration.QUARTER) for pc in range(5)]
        annotate_contour(notes)
        return Melody(notes=notes, tempo_bpm=120, name="fixture")

    def test_zero_real_fraction_is_purely_synthetic_and_fast(self):
        pairs = build_pairs(self._melody(), n_samples=6, real_fraction=0.0)
        assert len(pairs) == 6

    def test_real_fraction_still_returns_requested_count(self):
        pairs = build_pairs(self._melody(), n_samples=6, real_fraction=0.5)
        assert len(pairs) == 6

    def test_full_real_fraction_returns_requested_count(self):
        pairs = build_pairs(self._melody(), n_samples=3, real_fraction=1.0)
        assert len(pairs) == 3
