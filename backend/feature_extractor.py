"""
feature_extractor.py

Purpose
-------
The "Melody Representation" pipeline stage: turns a raw audio pitch contour
(from utils.audio) into segmented, quantized Note events, then annotates
every note with interval/contour/beat-position/phrase-boundary features so
the tokenizer has a complete Melody to encode. (MIDI sources skip straight
to `annotate_melody` since utils.midi already yields quantized notes.)

Dependencies
------------
- numpy
- backend.melody (Note, Melody, split_pitch)
- backend.config (get_default_config)
- backend.utils.audio (PitchFrame)
- backend.utils.quantization (quantize_duration, quantize_octave)
- backend.utils.contour (annotate_contour, detect_phrase_boundaries)

Public API
----------
- segment_pitch_contour() : list[PitchFrame] -> list[Note], onset-based segmentation
- annotate_melody()        : Melody -> Melody, fills in interval/contour/phrase fields
- extract_features()       : list[PitchFrame], tempo -> Melody, full pipeline stage
"""

from __future__ import annotations

import numpy as np

from backend.config import get_default_config
from backend.melody import Melody, Note, split_pitch
from backend.utils.audio import PitchFrame, hz_to_midi
from backend.utils.contour import annotate_contour, detect_phrase_boundaries
from backend.utils.quantization import quantize_duration, quantize_octave

_SEMITONE_CHANGE_THRESHOLD = 0.6  # fractional semitones that trigger a new note


def segment_pitch_contour(frames: list[PitchFrame], tempo_bpm: int) -> list[Note]:
    """Group consecutive frames with a stable pitch into discrete Note events,
    quantizing each segment's duration and octave to Nokia-legal values.

    Example:
        >>> fr = [PitchFrame(0.0, 440.0, 0.9), PitchFrame(0.1, 440.0, 0.9),
        ...       PitchFrame(0.2, 0.0, 0.0)]
        >>> notes = segment_pitch_contour(fr, tempo_bpm=120)
        >>> notes[0].pitch_class
        9
    """
    if not frames:
        return []

    hop = frames[1].time_seconds - frames[0].time_seconds if len(frames) > 1 else 0.05
    notes: list[Note] = []
    seg_start = frames[0].time_seconds
    seg_midi_values = []
    seg_confidences = []

    def _flush(end_time: float) -> None:
        if not seg_midi_values:
            return
        avg_midi = round(float(np.mean(seg_midi_values)))
        pitch_class, octave = split_pitch(avg_midi)
        notes.append(Note(
            pitch_class=pitch_class,
            octave=quantize_octave(octave),
            duration=quantize_duration(end_time - seg_start, tempo_bpm),
            beat_position=seg_start * tempo_bpm / 60.0,
            confidence=float(np.mean(seg_confidences)),
            is_rest=False,
        ))

    for frame in frames:
        if frame.frequency_hz <= 0:
            _flush(frame.time_seconds)
            seg_midi_values, seg_confidences = [], []
            seg_start = frame.time_seconds + hop
            continue

        midi_val = hz_to_midi(frame.frequency_hz)
        if seg_midi_values and abs(midi_val - np.mean(seg_midi_values)) > _SEMITONE_CHANGE_THRESHOLD:
            _flush(frame.time_seconds)
            seg_midi_values, seg_confidences = [], []
            seg_start = frame.time_seconds

        seg_midi_values.append(midi_val)
        seg_confidences.append(frame.confidence)

    if frames:
        _flush(frames[-1].time_seconds + hop)
    return notes


def annotate_melody(melody: Melody) -> Melody:
    """Fill in interval/contour/phrase-boundary features on an already-quantized
    Melody. Safe to call on both audio-derived and MIDI-derived melodies.

    Example:
        >>> from backend.config import NoteDuration
        >>> m = Melody([Note(0, 4, NoteDuration.QUARTER), Note(4, 4, NoteDuration.QUARTER)])
        >>> annotate_melody(m).notes[1].interval
        4
    """
    annotate_contour(melody.notes)
    beats = [4.0 / n.duration.value for n in melody.notes]
    detect_phrase_boundaries(melody.notes, beats_per_note=beats)
    return melody


def extract_features(frames: list[PitchFrame], tempo_bpm: int | None = None, name: str = "") -> Melody:
    """Full feature-extraction stage: pitch contour -> segmented, annotated Melody.

    Example:
        >>> fr = [PitchFrame(0.0, 440.0, 0.9)] * 5
        >>> extract_features(fr).notes[0].contour.value
        'same'
    """
    tempo = tempo_bpm or get_default_config().nokia.default_tempo
    notes = segment_pitch_contour(frames, tempo)
    return annotate_melody(Melody(notes=notes, tempo_bpm=tempo, name=name))


if __name__ == "__main__":
    frames = (
        [PitchFrame(i * 0.05, 440.0, 0.9) for i in range(4)]      # A4, ~0.2s
        + [PitchFrame(0.2, 0.0, 0.0)]                              # rest
        + [PitchFrame(0.25 + i * 0.05, 523.25, 0.85) for i in range(4)]  # C5
    )
    melody = extract_features(frames, tempo_bpm=120, name="self_test")

    assert len(melody.notes) == 2, f"expected 2 notes, got {len(melody.notes)}"
    assert melody.notes[0].pitch_class == 9   # A
    assert melody.notes[1].pitch_class == 0   # C
    assert melody.notes[1].contour.value == "up"
    print(f"feature_extractor.py OK — {[n.pitch_class for n in melody.notes]}, "
          f"contours={[n.contour.value for n in melody.notes]}")
