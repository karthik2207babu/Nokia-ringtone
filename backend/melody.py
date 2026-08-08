"""
melody.py

Purpose
-------
The single canonical data representation for a melody, shared by every stage
of the pipeline (feature extraction, tokenization, augmentation, RTTTL
conversion, model I/O). Nothing downstream should invent its own note format.

Dependencies
------------
- dataclasses, enum (stdlib)
- backend.config (NoteDuration)

Public API
----------
- Contour       : Enum, direction relative to the previous note
- Note          : dataclass, one musical event with full learned/derived features
- Melody        : dataclass, an ordered sequence of Notes with tempo metadata
- midi_pitch()  : (pitch_class, octave) -> absolute MIDI pitch number
- split_pitch() : absolute MIDI pitch number -> (pitch_class, octave)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from backend.config import NoteDuration


class Contour(Enum):
    """Melodic direction of a note relative to the one before it."""
    UP = "up"
    DOWN = "down"
    SAME = "same"

    @staticmethod
    def from_interval(interval: int) -> "Contour":
        """Classify a signed semitone interval into a contour direction.

        Example:
            >>> Contour.from_interval(3)
            <Contour.UP: 'up'>
        """
        if interval > 0:
            return Contour.UP
        if interval < 0:
            return Contour.DOWN
        return Contour.SAME


def midi_pitch(pitch_class: int, octave: int) -> int:
    """Combine a 0-11 pitch class and octave into an absolute MIDI pitch.

    Example:
        >>> midi_pitch(0, 4)  # C4 (middle C)
        60
    """
    return (octave + 1) * 12 + pitch_class


def split_pitch(midi_note: int) -> tuple[int, int]:
    """Split an absolute MIDI pitch into (pitch_class, octave).

    Example:
        >>> split_pitch(60)
        (0, 4)
    """
    return midi_note % 12, midi_note // 12 - 1


@dataclass
class Note:
    """One musical event, carrying both raw pitch info and derived features."""
    pitch_class: int              # 0-11, C=0 .. B=11
    octave: int                   # absolute octave, e.g. 5
    duration: NoteDuration        # RTTTL-legal duration
    interval: int = 0             # signed semitones from the previous note
    contour: Contour = Contour.SAME
    beat_position: float = 0.0    # 0.0-1.0 position within the melody
    confidence: float = 1.0       # 0.0-1.0, pitch-detection confidence
    is_phrase_boundary: bool = False
    is_rest: bool = False

    @property
    def midi(self) -> int:
        """Absolute MIDI pitch number for this note."""
        return midi_pitch(self.pitch_class, self.octave)


@dataclass
class Melody:
    """An ordered sequence of notes plus the tempo they were performed at."""
    notes: list[Note] = field(default_factory=list)
    tempo_bpm: int = 125
    name: str = ""

    def __len__(self) -> int:
        return len(self.notes)

    def pitch_sequence(self) -> list[int]:
        """Absolute MIDI pitches in order, rests included as -1.

        Example:
            >>> Melody([Note(0, 4, NoteDuration.QUARTER)]).pitch_sequence()
            [60]
        """
        return [-1 if n.is_rest else n.midi for n in self.notes]


if __name__ == "__main__":
    n1 = Note(pitch_class=0, octave=4, duration=NoteDuration.QUARTER)
    n2 = Note(pitch_class=4, octave=4, duration=NoteDuration.QUARTER, interval=4,
              contour=Contour.from_interval(4))
    melody = Melody(notes=[n1, n2], tempo_bpm=120, name="self_test")

    assert n1.midi == 60
    assert split_pitch(64) == (4, 4)
    assert n2.contour == Contour.UP
    assert melody.pitch_sequence() == [60, 64]
    assert len(melody) == 2
    print(f"melody.py OK — {melody.name}: {melody.pitch_sequence()} @ {melody.tempo_bpm} bpm")
