"""
augment_real.py

Purpose
-------
Review item #5: synthetic augmentation (augment.py) applies hand-designed
noise functions that only *resemble* real detector mistakes. This module
instead harvests the detector's *actual* mistakes: render a clean melody to
audio, run it back through the same AutocorrelationExtractor the production
pipeline uses, and treat whatever comes out the other side as the noisy
training target. Randomized synthesis (light noise, tempo/detune jitter) is
what gives repeated calls variety, since the detector itself is
deterministic given identical input audio.

Dependencies
------------
- numpy
- backend.config (get_default_config)
- backend.melody (Melody, Note)
- backend.utils.quantization (duration_to_seconds)
- backend.utils.pitch_extractors (AutocorrelationExtractor)
- backend.feature_extractor (extract_features)

Public API
----------
- synthesize_audio()    : Melody -> (waveform, sample_rate), simple additive synth
- harvest_real_noise()   : Melody -> Melody, round-trips through the real detector
- generate_real_pairs()  : Melody, n_samples -> list[(noisy, clean)] training pairs
"""

from __future__ import annotations

import copy

import numpy as np

from backend.config import get_default_config
from backend.feature_extractor import extract_features
from backend.melody import Melody
from backend.utils.pitch_extractors import AutocorrelationExtractor
from backend.utils.quantization import duration_to_seconds

_extractor = AutocorrelationExtractor()


def synthesize_audio(melody: Melody, sample_rate: int = 22050, noise_level: float = 0.02,
                      detune_cents: float = 0.0, tempo_jitter: float = 0.0) -> tuple[np.ndarray, int]:
    """Render a Melody to a mono waveform via simple additive sine synthesis,
    with optional light noise/detuning/tempo jitter to simulate recording
    variability across repeated calls.

    Example:
        >>> from backend.config import NoteDuration
        >>> from backend.melody import Note
        >>> m = Melody([Note(0, 5, NoteDuration.QUARTER)], tempo_bpm=120)
        >>> wave, sr = synthesize_audio(m)
        >>> len(wave) > 0
        True
    """
    effective_tempo = melody.tempo_bpm * (1.0 + tempo_jitter)
    detune_ratio = 2 ** (detune_cents / 1200.0)

    segments = []
    for note in melody.notes:
        duration_s = duration_to_seconds(note.duration, effective_tempo)
        n_samples = max(1, int(duration_s * sample_rate))
        t = np.arange(n_samples) / sample_rate

        if note.is_rest:
            segment = np.zeros(n_samples, dtype=np.float32)
        else:
            freq = 440.0 * 2 ** ((note.midi - 69) / 12) * detune_ratio
            segment = 0.4 * np.sin(2 * np.pi * freq * t)
            fade = min(200, n_samples // 4)
            if fade > 0:
                segment[:fade] *= np.linspace(0, 1, fade)
                segment[-fade:] *= np.linspace(1, 0, fade)

        if noise_level > 0:
            segment = segment + np.random.normal(0, noise_level, size=n_samples)
        segments.append(segment.astype(np.float32))

    waveform = np.concatenate(segments) if segments else np.zeros(0, dtype=np.float32)
    return waveform, sample_rate


def harvest_real_noise(melody: Melody, noise_level: float = 0.02, detune_cents: float = 0.0,
                        tempo_jitter: float = 0.0) -> Melody:
    """Render `melody` to audio and run it through the real AutocorrelationExtractor,
    returning whatever melody the detector actually reconstructs — including
    its genuine octave confusions, missed short notes, and timing drift.

    Example:
        >>> from backend.config import NoteDuration
        >>> from backend.melody import Note
        >>> m = Melody([Note(0, 5, NoteDuration.QUARTER)] * 3, tempo_bpm=120, name="t")
        >>> noisy = harvest_real_noise(m)
        >>> isinstance(noisy, Melody)
        True
    """
    cfg = get_default_config()
    waveform, sample_rate = synthesize_audio(melody, cfg.audio.sample_rate, noise_level,
                                              detune_cents, tempo_jitter)
    frames = _extractor.extract(waveform, sample_rate, cfg.audio)
    return extract_features(frames, tempo_bpm=melody.tempo_bpm, name=melody.name)


def generate_real_pairs(melody: Melody, n_samples: int = 50) -> list[tuple[Melody, Melody]]:
    """Generate `n_samples` (noisy, clean) pairs where the noisy side comes
    from the real detector round-trip rather than synthetic perturbation.
    Each sample gets independently randomized synthesis so the detector
    doesn't just reproduce the same mistake every time.

    Example:
        >>> from backend.config import NoteDuration
        >>> from backend.melody import Note
        >>> m = Melody([Note(pc % 12, 5, NoteDuration.QUARTER) for pc in range(4)], name="t")
        >>> pairs = generate_real_pairs(m, n_samples=3)
        >>> len(pairs)
        3
    """
    pairs = []
    for _ in range(n_samples):
        noisy = harvest_real_noise(
            melody,
            noise_level=float(np.random.uniform(0.0, 0.05)),
            detune_cents=float(np.random.uniform(-15, 15)),
            tempo_jitter=float(np.random.uniform(-0.05, 0.05)),
        )
        pairs.append((noisy, copy.deepcopy(melody)))
    return pairs


if __name__ == "__main__":
    from backend.config import NoteDuration
    from backend.melody import Note
    from backend.utils.contour import annotate_contour

    np.random.seed(0)
    notes = [Note(pc % 12, 5, NoteDuration.QUARTER) for pc in range(6)]
    annotate_contour(notes)
    melody = Melody(notes=notes, tempo_bpm=120, name="self_test")

    wave, sr = synthesize_audio(melody)
    assert len(wave) > 0 and sr == 22050

    noisy = harvest_real_noise(melody)
    assert isinstance(noisy, Melody)

    pairs = generate_real_pairs(melody, n_samples=5)
    assert len(pairs) == 5
    lengths = [len(n.notes) for n, _ in pairs]

    print(f"augment_real.py OK — synthesized {len(wave)} samples, detector round-trip "
          f"found {len(noisy.notes)} notes (clean={len(melody.notes)}), "
          f"5-sample real-noise lengths={lengths}")
