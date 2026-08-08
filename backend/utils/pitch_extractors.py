"""
utils/pitch_extractors.py

Purpose
-------
Makes the pitch-detection backend swappable instead of hardcoded, per review
item #3. AutocorrelationExtractor (the original numpy-only implementation)
always works. CREPEExtractor and BasicPitchExtractor wrap the real `crepe`
and `basic-pitch` libraries — both are optional heavy ML dependencies
(TensorFlow-based), so they raise a clear, actionable ImportError if not
installed rather than silently falling back or faking output. Select which
one runs via AudioConfig.pitch_extractor.

Why this matters for real songs (see review item #14): autocorrelation
assumes a monophonic signal and will get confused by polyphonic mixes
(vocals + guitar + drums). CREPE is a deep pitch tracker that's much more
robust on real recordings, including vocals. Basic Pitch goes further and
does polyphonic note transcription — closer to true "melody extraction"
from a full mix. Neither is a substitute for source separation (isolating
vocals/lead instrument first); that remains a documented gap, not something
this module claims to solve.

Dependencies
------------
- numpy
- backend.config (AudioConfig)
- backend.utils.audio (PitchFrame, estimate_pitch_contour)
- optional: crepe (pip install crepe tensorflow)
- optional: basic-pitch (pip install basic-pitch)

Public API
----------
- PitchExtractor        : ABC, extract(waveform, sample_rate) -> list[PitchFrame]
- AutocorrelationExtractor : always-available numpy implementation (default)
- CREPEExtractor          : wraps the `crepe` package, requires install
- BasicPitchExtractor     : wraps the `basic-pitch` package, requires install
- get_extractor()         : AudioConfig -> PitchExtractor, factory by name
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from backend.config import AudioConfig
from backend.utils.audio import PitchFrame, estimate_pitch_contour


class PitchExtractor(ABC):
    """Common interface every pitch-detection backend must implement."""

    @abstractmethod
    def extract(self, waveform: np.ndarray, sample_rate: int, cfg: AudioConfig) -> list[PitchFrame]:
        """Return a per-frame pitch contour for the given waveform."""


class AutocorrelationExtractor(PitchExtractor):
    """Lightweight numpy-only extractor. No extra install required. Best
    suited to monophonic or near-monophonic audio (e.g. a whistled or
    single-instrument recording) — struggles on dense polyphonic mixes."""

    def extract(self, waveform: np.ndarray, sample_rate: int, cfg: AudioConfig) -> list[PitchFrame]:
        return estimate_pitch_contour(waveform, sample_rate, cfg)


class CREPEExtractor(PitchExtractor):
    """Deep-learning pitch tracker (Kim et al. 2018), much more robust than
    autocorrelation on real recordings including vocals. Requires:
        pip install crepe tensorflow
    """

    def extract(self, waveform: np.ndarray, sample_rate: int, cfg: AudioConfig) -> list[PitchFrame]:
        try:
            import crepe
        except ImportError as exc:
            raise ImportError(
                "CREPEExtractor requires the 'crepe' package: pip install crepe tensorflow"
            ) from exc

        time_s, frequency, confidence, _ = crepe.predict(
            waveform, sample_rate, viterbi=True, step_size=int(1000 * cfg.hop_length / sample_rate),
        )
        return [
            PitchFrame(time_seconds=float(t), frequency_hz=float(f), confidence=float(c))
            for t, f, c in zip(time_s, frequency, confidence)
        ]


class BasicPitchExtractor(PitchExtractor):
    """Spotify's polyphonic note-transcription model — the closest of the
    three to true multi-instrument "melody extraction," since it estimates
    discrete notes rather than a single f0 track. Requires:
        pip install basic-pitch
    """

    def extract(self, waveform: np.ndarray, sample_rate: int, cfg: AudioConfig) -> list[PitchFrame]:
        try:
            from basic_pitch.inference import predict
        except ImportError as exc:
            raise ImportError(
                "BasicPitchExtractor requires the 'basic-pitch' package: pip install basic-pitch"
            ) from exc

        import tempfile

        import soundfile as sf

        with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
            sf.write(tmp.name, waveform, sample_rate)
            _, _, note_events = predict(tmp.name)

        # note_events: list of (start_s, end_s, pitch_midi, amplitude, ...) — resample
        # onto a fixed frame grid so downstream code sees the same PitchFrame shape
        # regardless of which extractor produced it.
        hop_s = cfg.hop_length / cfg.sample_rate
        duration = max((e[1] for e in note_events), default=0.0)
        frames: list[PitchFrame] = []
        t = 0.0
        while t <= duration:
            active = [e for e in note_events if e[0] <= t < e[1]]
            if active:
                pitch_midi = active[0][2]
                freq = 440.0 * 2 ** ((pitch_midi - 69) / 12)
                frames.append(PitchFrame(t, freq, float(active[0][3])))
            else:
                frames.append(PitchFrame(t, 0.0, 0.0))
            t += hop_s
        return frames


_EXTRACTORS = {
    "autocorrelation": AutocorrelationExtractor,
    "crepe": CREPEExtractor,
    "basic_pitch": BasicPitchExtractor,
}


def get_extractor(cfg: AudioConfig | None = None) -> PitchExtractor:
    """Instantiate the extractor named by AudioConfig.pitch_extractor.

    Example:
        >>> isinstance(get_extractor(), AutocorrelationExtractor)
        True
    """
    c = cfg or AudioConfig()
    if c.pitch_extractor not in _EXTRACTORS:
        raise ValueError(f"Unknown pitch_extractor '{c.pitch_extractor}', "
                          f"expected one of {list(_EXTRACTORS)}")
    return _EXTRACTORS[c.pitch_extractor]()


if __name__ == "__main__":
    cfg = AudioConfig(pitch_extractor="autocorrelation")
    extractor = get_extractor(cfg)
    assert isinstance(extractor, AutocorrelationExtractor)

    sr = 22050
    t = np.arange(sr) / sr
    tone = (0.5 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    frames = extractor.extract(tone, sr, cfg)
    voiced = [f for f in frames if f.frequency_hz > 0]
    assert voiced, "expected voiced frames from a pure tone"

    # CREPE / Basic Pitch are optional heavy deps — confirm they fail loudly
    # and informatively rather than silently, when not installed.
    for name in ("crepe", "basic_pitch"):
        try:
            get_extractor(AudioConfig(pitch_extractor=name)).extract(tone, sr, cfg)
            print(f"  ({name} is installed and ran successfully)")
        except ImportError as exc:
            assert "pip install" in str(exc)
            print(f"  ({name} not installed — raised a clear, actionable ImportError, as expected)")

    print(f"pitch_extractors.py OK — autocorrelation found {len(voiced)}/{len(frames)} voiced frames")
