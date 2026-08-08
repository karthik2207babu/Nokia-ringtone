"""
tokenizer.py

Purpose
-------
Encode a Melody into the factorized token streams the model actually trains
on (separate small vocabularies for pitch class, duration, octave, and
contour) rather than one large combinatorial vocabulary. Never trains on
RTTTL strings directly — this is the model's only view of a melody.

Dependencies
------------
- torch
- backend.config (NoteDuration, get_default_config)
- backend.melody (Contour, Melody, Note)

Public API
----------
- SPECIAL_TOKENS       : dict of reserved token ids (PAD, BOS, EOS, REST)
- EncodedMelody         : dataclass, factorized token tensors + confidence/beat features
- encode_melody()       : Melody -> EncodedMelody
- decode_melody()       : EncodedMelody, tempo -> Melody (inverse of encode_melody)
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from backend.config import NoteDuration, get_default_config
from backend.melody import Contour, Melody, Note

SPECIAL_TOKENS = {"PAD": 0, "BOS": 1, "EOS": 2, "REST": 3}
_NUM_SPECIAL = len(SPECIAL_TOKENS)

_DURATIONS = list(NoteDuration)
_CONTOURS = list(Contour)


@dataclass
class EncodedMelody:
    """Parallel factorized token streams for one melody (length N, no BOS/EOS
    on the raw streams — those are added by the model's data loader)."""
    pitch_class: torch.Tensor    # (N,) long, values in [0, 12) or REST
    duration: torch.Tensor       # (N,) long
    octave: torch.Tensor         # (N,) long, 0-indexed within Nokia range
    contour: torch.Tensor        # (N,) long
    beat_position: torch.Tensor  # (N,) float
    confidence: torch.Tensor     # (N,) float

    def __len__(self) -> int:
        return self.pitch_class.shape[0]


def encode_melody(melody: Melody) -> EncodedMelody:
    """Convert a Melody into factorized integer/float tensors.

    Example:
        >>> from backend.config import NoteDuration
        >>> m = Melody([Note(0, 5, NoteDuration.QUARTER)])
        >>> encode_melody(m).pitch_class.tolist()
        [4]
    """
    cfg = get_default_config()
    min_octave = cfg.nokia.min_octave

    pitch_ids, dur_ids, oct_ids, con_ids, beats, confs = [], [], [], [], [], []
    for note in melody.notes:
        pitch_ids.append(SPECIAL_TOKENS["REST"] if note.is_rest
                          else _NUM_SPECIAL + note.pitch_class)
        dur_ids.append(_NUM_SPECIAL + _DURATIONS.index(note.duration))
        oct_ids.append(_NUM_SPECIAL + max(0, note.octave - min_octave))
        con_ids.append(_NUM_SPECIAL + _CONTOURS.index(note.contour))
        beats.append(note.beat_position)
        confs.append(note.confidence)

    return EncodedMelody(
        pitch_class=torch.tensor(pitch_ids, dtype=torch.long),
        duration=torch.tensor(dur_ids, dtype=torch.long),
        octave=torch.tensor(oct_ids, dtype=torch.long),
        contour=torch.tensor(con_ids, dtype=torch.long),
        beat_position=torch.tensor(beats, dtype=torch.float32),
        confidence=torch.tensor(confs, dtype=torch.float32),
    )


def decode_melody(encoded: EncodedMelody, tempo_bpm: int, name: str = "") -> Melody:
    """Invert `encode_melody`, reconstructing a canonical Melody.

    Example:
        >>> from backend.config import NoteDuration
        >>> m = Melody([Note(0, 5, NoteDuration.QUARTER)])
        >>> decode_melody(encode_melody(m), tempo_bpm=120).notes[0].pitch_class
        0
    """
    cfg = get_default_config()
    min_octave = cfg.nokia.min_octave

    notes: list[Note] = []
    for i in range(len(encoded)):
        pitch_token = int(encoded.pitch_class[i])
        is_rest = pitch_token == SPECIAL_TOKENS["REST"]
        pitch_class = 0 if is_rest else pitch_token - _NUM_SPECIAL
        duration = _DURATIONS[int(encoded.duration[i]) - _NUM_SPECIAL]
        octave = min_octave + (int(encoded.octave[i]) - _NUM_SPECIAL)
        contour = _CONTOURS[int(encoded.contour[i]) - _NUM_SPECIAL]

        notes.append(Note(
            pitch_class=pitch_class,
            octave=octave,
            duration=duration,
            contour=contour,
            beat_position=float(encoded.beat_position[i]),
            confidence=float(encoded.confidence[i]),
            is_rest=is_rest,
        ))
    return Melody(notes=notes, tempo_bpm=tempo_bpm, name=name)


if __name__ == "__main__":
    from backend.utils.contour import annotate_contour

    notes = [
        Note(pitch_class=0, octave=5, duration=NoteDuration.QUARTER),
        Note(pitch_class=7, octave=5, duration=NoteDuration.EIGHTH),
        Note(pitch_class=0, octave=5, duration=NoteDuration.QUARTER, is_rest=True),
    ]
    annotate_contour(notes)
    melody = Melody(notes=notes, tempo_bpm=140, name="self_test")

    encoded = encode_melody(melody)
    decoded = decode_melody(encoded, tempo_bpm=melody.tempo_bpm, name=melody.name)

    assert len(encoded) == 3
    assert [n.pitch_class for n in decoded.notes] == [0, 7, 0]
    assert decoded.notes[2].is_rest is True
    assert decoded.notes[1].duration == NoteDuration.EIGHTH
    print(f"tokenizer.py OK — pitch tokens {encoded.pitch_class.tolist()} "
          f"round-tripped through decode_melody")
