"""
converter.py

Purpose
-------
The ONLY module allowed to touch RTTTL syntax. Fully deterministic and
rule-based by design (per spec: "RTTTL syntax generation must remain
deterministic. Only the musical reasoning should be learned."). Serializes a
canonical Melody to a valid RTTTL string, and parses RTTTL back to a Melody
for evaluation-only use against the Nokia RTTTL Archive.

Dependencies
------------
- re
- backend.config (NoteDuration, NokiaConstraints)
- backend.melody (Melody, Note)

Public API
----------
- PITCH_NAMES        : tuple[str], index-aligned with Note.pitch_class (0=C ... 11=B)
- melody_to_rtttl()    : Melody -> str, deterministic RTTTL serialization
- rtttl_to_melody()    : str -> Melody, parses an existing RTTTL ringtone (eval only)
"""

from __future__ import annotations

import re

from backend.config import NokiaConstraints, NoteDuration
from backend.melody import Melody, Note

PITCH_NAMES = ("c", "c#", "d", "d#", "e", "f", "f#", "g", "g#", "a", "a#", "b")

_NOTE_TOKEN_RE = re.compile(
    r"(?P<duration>\d+)?(?P<pitch>[a-gA-G]#?|[pP])(?P<dot>\.)?(?P<octave>\d)?"
)


def _format_note(note: Note, default_duration: NoteDuration, default_octave: int) -> str:
    """Render one Note as an RTTTL note token, omitting fields that match the
    header defaults (RTTTL convention — keeps output compact)."""
    duration_str = "" if note.duration == default_duration else str(note.duration.value)
    if note.is_rest:
        return f"{duration_str}p"
    pitch_str = PITCH_NAMES[note.pitch_class]
    octave_str = "" if note.octave == default_octave else str(note.octave)
    return f"{duration_str}{pitch_str}{octave_str}"


def melody_to_rtttl(melody: Melody, constraints: NokiaConstraints | None = None) -> str:
    """Deterministically serialize a canonical Melody into an RTTTL string.

    Example:
        >>> m = Melody([Note(0, 6, NoteDuration.QUARTER), Note(4, 6, NoteDuration.EIGHTH)],
        ...             tempo_bpm=125, name="Test")
        >>> melody_to_rtttl(m)
        'Test:d=4,o=6,b=125:c,8e'
    """
    c = constraints or NokiaConstraints()
    default_duration = NoteDuration.QUARTER
    default_octave = c.default_octave
    name = (melody.name or "Melody")[:10]

    tokens = [_format_note(n, default_duration, default_octave) for n in melody.notes]
    header = f"d={default_duration.value},o={default_octave},b={melody.tempo_bpm}"
    return f"{name}:{header}:{','.join(tokens)}"


def rtttl_to_melody(rtttl: str) -> Melody:
    """Parse an RTTTL string into a canonical Melody. Used only for ingesting
    the Nokia RTTTL Archive as an evaluation set — never as training input.

    Example:
        >>> rtttl_to_melody('Test:d=4,o=6,b=125:c,8e').notes[1].duration
        <NoteDuration.EIGHTH: 8>
    """
    name, header, body = rtttl.split(":")
    defaults = dict(item.split("=") for item in header.split(","))
    default_duration = NoteDuration(int(defaults.get("d", 4)))
    default_octave = int(defaults.get("o", 6))
    tempo_bpm = int(defaults.get("b", 125))

    notes: list[Note] = []
    for raw_token in body.split(","):
        match = _NOTE_TOKEN_RE.fullmatch(raw_token.strip())
        if not match:
            continue
        duration = NoteDuration(int(match["duration"])) if match["duration"] else default_duration
        octave = int(match["octave"]) if match["octave"] else default_octave

        if match["pitch"].lower() == "p":
            notes.append(Note(pitch_class=0, octave=octave, duration=duration, is_rest=True))
            continue

        pitch_class = PITCH_NAMES.index(match["pitch"].lower())
        notes.append(Note(pitch_class=pitch_class, octave=octave, duration=duration))

    return Melody(notes=notes, tempo_bpm=tempo_bpm, name=name)


if __name__ == "__main__":
    original = Melody(
        notes=[
            Note(pitch_class=0, octave=6, duration=NoteDuration.QUARTER),
            Note(pitch_class=4, octave=6, duration=NoteDuration.EIGHTH),
            Note(pitch_class=0, octave=6, duration=NoteDuration.QUARTER, is_rest=True),
            Note(pitch_class=7, octave=5, duration=NoteDuration.QUARTER),
        ],
        tempo_bpm=125,
        name="SelfTest",
    )

    rtttl = melody_to_rtttl(original)
    assert rtttl == "SelfTest:d=4,o=6,b=125:c,8e,p,g5", rtttl

    roundtrip = rtttl_to_melody(rtttl)
    assert [n.pitch_class for n in roundtrip.notes] == [0, 4, 0, 7]
    assert [n.duration for n in roundtrip.notes] == [
        NoteDuration.QUARTER, NoteDuration.EIGHTH, NoteDuration.QUARTER, NoteDuration.QUARTER,
    ]
    assert roundtrip.notes[2].is_rest is True
    assert roundtrip.notes[3].octave == 5
    assert roundtrip.tempo_bpm == 125

    print(f"converter.py OK — '{rtttl}' round-tripped through rtttl_to_melody")
