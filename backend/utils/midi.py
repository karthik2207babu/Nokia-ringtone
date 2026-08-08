"""
utils/midi.py

Purpose
-------
Load a MIDI file and reduce it to a single monophonic melody line (the top
voice at each point in time), used both for training-data ground truth
(Lakh/MAESTRO/NES-MDB) and for MP4-derived audio once it's been transcribed.

Dependencies
------------
- mido (pip install mido)
- backend.config (NoteDuration)
- backend.melody (Note, Melody, split_pitch)
- backend.utils.quantization (quantize_duration, quantize_octave)

Public API
----------
- RawNoteEvent       : dataclass, (midi_pitch, start_seconds, duration_seconds)
- extract_events()    : Path -> list[RawNoteEvent], monophonic top-voice reduction
- events_to_melody()  : list[RawNoteEvent], tempo -> Melody (quantized)
- load_melody()       : Path -> Melody, convenience wrapper for the two above
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mido

from backend.melody import Melody, Note, split_pitch
from backend.utils.quantization import quantize_duration, quantize_octave

_DEFAULT_TEMPO_BPM = 120


@dataclass
class RawNoteEvent:
    """A single note-on/note-off pair reduced from raw MIDI messages."""
    pitch: int             # absolute MIDI pitch
    start_seconds: float
    duration_seconds: float


def _tempo_bpm(midi_file: mido.MidiFile) -> int:
    for track in midi_file.tracks:
        for msg in track:
            if msg.type == "set_tempo":
                return round(mido.tempo2bpm(msg.tempo))
    return _DEFAULT_TEMPO_BPM


def extract_events(path: Path) -> list[RawNoteEvent]:
    """Parse a MIDI file and collapse simultaneous notes to the highest pitch
    (a simple but effective monophonic melody-line heuristic).

    Example:
        >>> events = extract_events(Path("song.mid"))  # doctest: +SKIP
    """
    midi_file = mido.MidiFile(str(path))
    ticks_per_beat = midi_file.ticks_per_beat
    tempo_bpm = _tempo_bpm(midi_file)
    seconds_per_tick = (60.0 / tempo_bpm) / ticks_per_beat

    active: dict[int, float] = {}
    raw_events: list[RawNoteEvent] = []
    clock = 0.0

    for msg in mido.merge_tracks(midi_file.tracks):
        clock += msg.time * seconds_per_tick
        if msg.type == "note_on" and msg.velocity > 0:
            active[msg.note] = clock
        elif msg.type in ("note_off", "note_on") and msg.note in active:
            start = active.pop(msg.note)
            if clock > start:
                raw_events.append(RawNoteEvent(msg.note, start, clock - start))

    raw_events.sort(key=lambda e: e.start_seconds)
    return _reduce_to_monophonic(raw_events)


def _reduce_to_monophonic(events: list[RawNoteEvent]) -> list[RawNoteEvent]:
    """Where notes overlap in time, keep only the highest-pitched one."""
    if not events:
        return []
    kept = [events[0]]
    for event in events[1:]:
        prev = kept[-1]
        overlaps = event.start_seconds < prev.start_seconds + prev.duration_seconds
        if overlaps and event.pitch <= prev.pitch:
            continue
        if overlaps and event.pitch > prev.pitch:
            kept[-1] = RawNoteEvent(prev.pitch, prev.start_seconds,
                                     event.start_seconds - prev.start_seconds)
        kept.append(event)
    return kept


def events_to_melody(events: list[RawNoteEvent], tempo_bpm: int, name: str = "") -> Melody:
    """Quantize raw timed note events into a canonical, RTTTL-legal Melody.

    Example:
        >>> ev = [RawNoteEvent(60, 0.0, 0.5)]
        >>> events_to_melody(ev, tempo_bpm=120).notes[0].pitch_class
        0
    """
    notes: list[Note] = []
    for event in events:
        pitch_class, octave = split_pitch(event.pitch)
        notes.append(Note(
            pitch_class=pitch_class,
            octave=quantize_octave(octave),
            duration=quantize_duration(event.duration_seconds, tempo_bpm),
            beat_position=event.start_seconds * tempo_bpm / 60.0,
            confidence=1.0,
        ))
    return Melody(notes=notes, tempo_bpm=tempo_bpm, name=name)


def load_melody(path: Path) -> Melody:
    """Load a MIDI file straight into a canonical Melody.

    Example:
        >>> melody = load_melody(Path("song.mid"))  # doctest: +SKIP
    """
    midi_file = mido.MidiFile(str(path))
    tempo_bpm = _tempo_bpm(midi_file)
    events = extract_events(path)
    return events_to_melody(events, tempo_bpm, name=path.stem)


if __name__ == "__main__":
    import tempfile

    scratch = mido.MidiFile()
    track = mido.MidiTrack()
    scratch.tracks.append(track)
    track.append(mido.Message("note_on", note=60, velocity=64, time=0))
    track.append(mido.Message("note_off", note=60, velocity=0, time=480))
    track.append(mido.Message("note_on", note=64, velocity=64, time=0))
    track.append(mido.Message("note_off", note=64, velocity=0, time=480))

    with tempfile.TemporaryDirectory() as tmp:
        midi_path = Path(tmp) / "self_test.mid"
        scratch.save(midi_path)

        melody = load_melody(midi_path)
        assert len(melody.notes) == 2
        assert melody.notes[0].pitch_class == 0   # C
        assert melody.notes[1].pitch_class == 4   # E
        print(f"midi.py OK — extracted {len(melody.notes)} notes "
              f"at {melody.tempo_bpm} bpm")
