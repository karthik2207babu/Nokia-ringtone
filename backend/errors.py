"""
errors.py

Purpose
-------
Structured error reporting for the pipeline. Every stage that can fail
raises a PipelineError tagged with which stage failed, so app.py can return
a JSON body the frontend can act on (e.g. "pitch_detection failed" vs
"upload failed") instead of an opaque 500.

Dependencies
------------
- enum

Public API
----------
- PipelineStage   : Enum of every named pipeline stage, in execution order
- PipelineError    : Exception carrying (stage, message, details) + to_dict()
"""

from __future__ import annotations

from enum import Enum


class PipelineStage(str, Enum):
    """Every stage the pipeline passes through, in execution order."""
    UPLOAD = "upload"
    AUDIO_EXTRACTION = "audio_extraction"
    PITCH_DETECTION = "pitch_detection"
    FEATURE_EXTRACTION = "feature_extraction"
    MODEL_INFERENCE = "model_inference"
    RTTTL_CONVERSION = "rtttl_conversion"


class PipelineError(Exception):
    """Raised when a specific pipeline stage fails, carrying enough context
    for the API layer to return a structured, debuggable error response."""

    def __init__(self, stage: PipelineStage, message: str, details: str = ""):
        self.stage = stage
        self.message = message
        self.details = details
        super().__init__(f"[{stage.value}] {message}: {details}")

    def to_dict(self) -> dict[str, str]:
        """Serialize to the JSON shape the frontend expects.

        Example:
            >>> PipelineError(PipelineStage.PITCH_DETECTION, "Pitch detector failed",
            ...                "no voiced frames found").to_dict()
            {'stage': 'pitch_detection', 'message': 'Pitch detector failed', 'details': 'no voiced frames found'}
        """
        return {"stage": self.stage.value, "message": self.message, "details": self.details}


if __name__ == "__main__":
    err = PipelineError(PipelineStage.MODEL_INFERENCE, "Inference crashed", "CUDA out of memory")
    payload = err.to_dict()

    assert payload == {
        "stage": "model_inference", "message": "Inference crashed", "details": "CUDA out of memory",
    }
    assert str(err) == "[model_inference] Inference crashed: CUDA out of memory"
    print(f"errors.py OK — {payload}")
