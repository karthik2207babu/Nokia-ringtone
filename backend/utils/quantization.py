"""
utils/quantization.py

Purpose
-------
Deterministic rules for snapping continuous audio-derived values (seconds,
arbitrary octaves) onto the discrete grid Nokia hardware can actually play.
This is intentionally NOT learned — it's the rule-based backbone the AI
model's predictions are always clamped to before RTTTL serialization.

Dependencies
------------
- backend.config (NoteDuration, NokiaConstraints)

Public API
----------
- quantize_duration()  : seconds + tempo -> nearest legal NoteDuration
- quantize_octave()    : arbitrary octave -> nearest Nokia-legal octave
- duration_to_seconds(): NoteDuration + tempo -> seconds (inverse of quantize_duration)
"""

from __future__ import annotations

from backend.config import NokiaConstraints, NoteDuration


def duration_to_seconds(duration: NoteDuration, tempo_bpm: int) -> float:
    """Convert an RTTTL note duration to seconds at a given tempo.

    A quarter note duration is one beat by definition, so seconds-per-beat
    scales inversely with the duration's denominator relative to 4.

    Example:
        >>> round(duration_to_seconds(NoteDuration.QUARTER, 120), 3)
        0.5
    """
    seconds_per_beat = 60.0 / tempo_bpm
    return seconds_per_beat * (4.0 / duration.value)


def quantize_duration(seconds: float, tempo_bpm: int) -> NoteDuration:
    """Snap a raw note length in seconds to the closest legal RTTTL duration.

    Example:
        >>> quantize_duration(0.48, 120)
        <NoteDuration.QUARTER: 4>
    """
    candidates = list(NoteDuration)
    return min(candidates, key=lambda d: abs(duration_to_seconds(d, tempo_bpm) - seconds))


def quantize_octave(octave: int, constraints: NokiaConstraints | None = None) -> int:
    """Clamp an octave into the Nokia-legal range, preserving pitch class by
    shifting in full octaves when out of range.

    Example:
        >>> quantize_octave(2)
        4
        >>> quantize_octave(9)
        7
    """
    c = constraints or NokiaConstraints()
    return max(c.min_octave, min(c.max_octave, octave))


if __name__ == "__main__":
    assert quantize_duration(0.48, 120) == NoteDuration.QUARTER
    assert quantize_duration(0.9, 120) == NoteDuration.HALF
    assert quantize_octave(2) == 4
    assert quantize_octave(9) == 7
    assert quantize_octave(6) == 6
    assert round(duration_to_seconds(NoteDuration.EIGHTH, 120), 3) == 0.25
    print("quantization.py OK — 0.48s @ 120bpm ->",
          quantize_duration(0.48, 120))
