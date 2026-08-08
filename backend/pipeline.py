"""
pipeline.py

Purpose
-------
Wires every pipeline stage together into one call: MP4/audio in, RTTTL string
out. This is the only module that knows the full stage order — each stage
itself stays agnostic of its neighbors, so stages can be tested and swapped
independently (e.g. swapping model/lstm.py for model/transformer.py later,
or swapping the pitch extractor via config).

Every stage is wrapped so failures raise a PipelineError tagged with exactly
which stage failed (see errors.py) — app.py turns that straight into a
structured JSON error the frontend can display. Stage transitions are also
logged, so `Audio Loaded -> Pitch Extraction -> ... -> Completed` is visible
in server logs even on success.

Dependencies
------------
- logging, json, pathlib
- backend.config (Config, get_default_config)
- backend.errors (PipelineError, PipelineStage)
- backend.utils.audio (extract_waveform)
- backend.utils.pitch_extractors (get_extractor)
- backend.feature_extractor (extract_features)
- backend.converter (melody_to_rtttl)
- backend.model.inference (load_model, correct_melody)
- backend.model.lstm (MelodyCorrectorLSTM)

Public API
----------
- mp4_to_rtttl() : Path, checkpoint Path | None, debug_dir Path | None -> str
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from backend.config import Config, get_default_config
from backend.converter import melody_to_rtttl
from backend.errors import PipelineError, PipelineStage
from backend.feature_extractor import extract_features
from backend.melody import Melody
from backend.model.inference import correct_melody, load_model
from backend.model.lstm import MelodyCorrectorLSTM
from backend.utils.audio import extract_waveform
from backend.utils.pitch_extractors import get_extractor

logger = logging.getLogger("nokia_melody_ai.pipeline")


def _melody_to_debug_dict(melody: Melody) -> dict:
    return {
        "name": melody.name,
        "tempo_bpm": melody.tempo_bpm,
        "notes": [
            {"pitch_class": n.pitch_class, "octave": n.octave, "duration": n.duration.value,
             "contour": n.contour.value, "is_rest": n.is_rest, "confidence": round(n.confidence, 3)}
            for n in melody.notes
        ],
    }


def mp4_to_rtttl(media_path: Path, checkpoint_path: Path | None = None,
                  cfg: Config | None = None, name: str | None = None,
                  debug_dir: Path | None = None) -> str:
    """Run the full pipeline: MP4 -> audio -> pitch -> features -> AI
    compression -> deterministic RTTTL serialization.

    If `checkpoint_path` is None, an untrained model is used (structural
    demo only — see model/inference.py for what "correction" means here).
    If `debug_dir` is given, dumps extracted/corrected notes and the final
    RTTTL to `{debug_dir}/{name}.json` for inspection (review item #8).

    Raises PipelineError tagged with the exact failing stage.

    Example:
        >>> rtttl = mp4_to_rtttl(Path("song.mp4"))  # doctest: +SKIP
    """
    c = cfg or get_default_config()
    song_name = name or media_path.stem
    logger.info("[%s] starting: %s", song_name, media_path)

    try:
        waveform, sample_rate = extract_waveform(media_path, c.audio)
        logger.info("[%s] Audio Loaded (%d samples @ %dHz)", song_name, len(waveform), sample_rate)
    except Exception as exc:
        raise PipelineError(PipelineStage.AUDIO_EXTRACTION, "Failed to decode audio", str(exc)) from exc

    try:
        extractor = get_extractor(c.audio)
        frames = extractor.extract(waveform, sample_rate, c.audio)
        if not any(f.frequency_hz > 0 for f in frames):
            raise ValueError("no voiced frames detected — audio may be silent or unpitched")
        logger.info("[%s] Pitch Extraction (%s, %d frames)", song_name, type(extractor).__name__, len(frames))
    except Exception as exc:
        raise PipelineError(PipelineStage.PITCH_DETECTION, "Pitch detector failed", str(exc)) from exc

    try:
        raw_melody = extract_features(frames, tempo_bpm=c.nokia.default_tempo, name=song_name)
        logger.info("[%s] Feature Extraction (%d notes)", song_name, len(raw_melody.notes))
    except Exception as exc:
        raise PipelineError(PipelineStage.FEATURE_EXTRACTION, "Feature extraction failed", str(exc)) from exc

    try:
        model = load_model(checkpoint_path, c) if checkpoint_path else MelodyCorrectorLSTM(c.model)
        model.eval()
        max_len = min(c.nokia.max_melody_notes, max(len(raw_melody.notes), 1))
        cleaned_melody = correct_melody(model, raw_melody, max_len=max_len)
        logger.info("[%s] Inference (%d notes -> %d notes)", song_name, len(raw_melody.notes), len(cleaned_melody.notes))
    except Exception as exc:
        raise PipelineError(PipelineStage.MODEL_INFERENCE, "Model inference failed", str(exc)) from exc

    try:
        rtttl = melody_to_rtttl(cleaned_melody, c.nokia)
        logger.info("[%s] Completed -> %s", song_name, rtttl)
    except Exception as exc:
        raise PipelineError(PipelineStage.RTTTL_CONVERSION, "RTTTL serialization failed", str(exc)) from exc

    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "extracted_notes": _melody_to_debug_dict(raw_melody),
            "corrected_notes": _melody_to_debug_dict(cleaned_melody),
            "rtttl": rtttl,
        }
        (debug_dir / f"{song_name}.json").write_text(json.dumps(payload, indent=2))
        logger.info("[%s] debug artifacts written to %s", song_name, debug_dir / f"{song_name}.json")

    return rtttl


if __name__ == "__main__":
    import subprocess
    import tempfile

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    with tempfile.TemporaryDirectory() as tmp:
        wav_path = Path(tmp) / "self_test.wav"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
             "-ar", "22050", str(wav_path)],
            check=True,
        )

        debug_dir = Path(tmp) / "debug"
        rtttl = mp4_to_rtttl(wav_path, checkpoint_path=None, name="SelfTest", debug_dir=debug_dir)

        assert isinstance(rtttl, str)
        assert rtttl.startswith("SelfTest:")
        assert (debug_dir / "SelfTest.json").exists()

        # Confirm a failing stage raises a correctly-tagged PipelineError.
        try:
            mp4_to_rtttl(Path(tmp) / "does_not_exist.wav", name="Missing")
            raise AssertionError("expected PipelineError for a missing file")
        except PipelineError as e:
            assert e.stage == PipelineStage.AUDIO_EXTRACTION
            print(f"  correctly raised PipelineError at stage='{e.stage.value}' for a missing file")

    print(f"pipeline.py OK — synthetic 440Hz tone -> '{rtttl}' (debug artifacts written)")
