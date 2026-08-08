"""
utils/audio.py

Purpose
-------
Turn an MP4 (or any ffmpeg-readable media file) into a mono PCM waveform,
then estimate a frame-by-frame pitch (f0) contour using autocorrelation.
Deliberately dependency-light: ffmpeg (system binary, already required for
any audio work) + numpy, no librosa/torchaudio needed for this stage.

Dependencies
------------
- ffmpeg (system binary, invoked via subprocess)
- numpy
- backend.config (AudioConfig)

Public API
----------
- PitchFrame           : dataclass, (time_seconds, frequency_hz, confidence)
- extract_waveform()    : Path -> (np.ndarray mono float32, sample_rate)
- estimate_pitch_contour(): waveform -> list[PitchFrame] via autocorrelation
- hz_to_midi()          : frequency in Hz -> fractional MIDI pitch number
"""

from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from backend.config import AudioConfig


@dataclass
class PitchFrame:
    """One analysis frame's pitch estimate."""
    time_seconds: float
    frequency_hz: float   # 0.0 means "unvoiced / silent"
    confidence: float     # 0.0-1.0, normalized autocorrelation peak strength


def extract_waveform(path: Path, cfg: AudioConfig | None = None) -> tuple[np.ndarray, int]:
    """Decode any ffmpeg-readable media file to mono float32 PCM via a raw
    ffmpeg pipe (no wav file round-trip needed).

    Example:
        >>> wav, sr = extract_waveform(Path("song.mp4"))  # doctest: +SKIP
    """
    c = cfg or AudioConfig()
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(path),
        "-f", "f32le", "-ac", "1", "-ar", str(c.sample_rate), "-",
    ]
    result = subprocess.run(cmd, capture_output=True, check=True)
    waveform = np.frombuffer(result.stdout, dtype=np.float32)
    return waveform, c.sample_rate


def hz_to_midi(frequency_hz: float) -> float:
    """Convert a frequency in Hz to a fractional MIDI pitch number.

    Example:
        >>> round(hz_to_midi(440.0), 2)
        69.0
    """
    if frequency_hz <= 0:
        return 0.0
    return 69.0 + 12.0 * np.log2(frequency_hz / 440.0)


def _autocorrelate_frame(frame: np.ndarray, sample_rate: int, cfg: AudioConfig) -> tuple[float, float]:
    """Estimate (frequency_hz, confidence) for one frame via normalized
    autocorrelation, restricted to the AudioConfig fmin/fmax search range."""
    frame = frame - frame.mean()
    energy = np.dot(frame, frame)
    if energy < 1e-8:
        return 0.0, 0.0

    autocorr = np.correlate(frame, frame, mode="full")[len(frame) - 1:]
    autocorr /= autocorr[0]

    min_lag = int(sample_rate / cfg.fmax_hz)
    max_lag = min(int(sample_rate / cfg.fmin_hz), len(autocorr) - 1)
    if max_lag <= min_lag:
        return 0.0, 0.0

    search = autocorr[min_lag:max_lag]
    peak_idx = int(np.argmax(search)) + min_lag
    confidence = float(autocorr[peak_idx])
    if confidence < 0.3:
        return 0.0, confidence
    return sample_rate / peak_idx, confidence


def estimate_pitch_contour(waveform: np.ndarray, sample_rate: int,
                            cfg: AudioConfig | None = None) -> list[PitchFrame]:
    """Slide a window over the waveform, estimating pitch per frame.

    Example:
        >>> sr = 22050
        >>> t = np.arange(sr) / sr
        >>> tone = np.sin(2 * np.pi * 440 * t).astype(np.float32)
        >>> frames = estimate_pitch_contour(tone, sr)
        >>> round(frames[5].frequency_hz)  # doctest: +SKIP
        440
    """
    c = cfg or AudioConfig()
    frames: list[PitchFrame] = []
    for start in range(0, len(waveform) - c.frame_length, c.hop_length):
        window = waveform[start:start + c.frame_length]
        db = 20 * np.log10(np.sqrt(np.mean(window ** 2)) + 1e-9)
        if db < c.silence_threshold_db:
            frames.append(PitchFrame(start / sample_rate, 0.0, 0.0))
            continue
        freq, conf = _autocorrelate_frame(window, sample_rate, c)
        frames.append(PitchFrame(start / sample_rate, freq, conf))
    return frames


if __name__ == "__main__":
    sr = 22050
    duration_s = 1.0
    t = np.arange(int(sr * duration_s)) / sr
    test_tone = (0.5 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)  # A4

    frames = estimate_pitch_contour(test_tone, sr)
    voiced = [f for f in frames if f.frequency_hz > 0]
    assert voiced, "expected at least one voiced frame"

    avg_freq = float(np.mean([f.frequency_hz for f in voiced]))
    avg_midi = hz_to_midi(avg_freq)
    assert abs(avg_freq - 440.0) < 5.0, f"expected ~440Hz, got {avg_freq:.1f}Hz"
    assert abs(avg_midi - 69.0) < 0.5

    print(f"audio.py OK — {len(voiced)}/{len(frames)} voiced frames, "
          f"avg {avg_freq:.1f}Hz (MIDI {avg_midi:.1f})")
