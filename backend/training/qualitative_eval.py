"""
training/qualitative_eval.py

Purpose
-------
Review item #7: numeric accuracy alone hides *how* a model fails. This
script runs a handful of melodies through the full noisy -> predicted ->
RTTTL chain and saves each one as a readable JSON file, so failures are
visible at a glance instead of buried in an aggregate score.

Dependencies
------------
- json, pathlib
- backend.melody (Melody)
- backend.converter (melody_to_rtttl)
- backend.model.inference (correct_melody)

Public API
----------
- melody_summary()     : Melody -> list[str], compact "C4 E4 rest G4" style summary
- qualitative_case()    : model, noisy, clean -> dict, one full inspection record
- save_qualitative_eval(): model, list[(noisy, clean)], out_dir -> list[Path]
"""

from __future__ import annotations

import json
from pathlib import Path

from backend.converter import PITCH_NAMES, melody_to_rtttl
from backend.melody import Melody
from backend.model.inference import correct_melody


def melody_summary(melody: Melody) -> list[str]:
    """Render a Melody as a compact, human-scannable list of note names.

    Example:
        >>> from backend.config import NoteDuration
        >>> from backend.melody import Note
        >>> melody_summary(Melody([Note(0, 5, NoteDuration.QUARTER)]))
        ['C5']
    """
    return [
        "rest" if n.is_rest else f"{PITCH_NAMES[n.pitch_class].upper()}{n.octave}"
        for n in melody.notes
    ]


def qualitative_case(model, noisy: Melody, clean: Melody) -> dict:
    """Build one full inspection record: original -> noisy -> predicted -> RTTTL.

    Example:
        >>> from backend.config import NoteDuration
        >>> from backend.melody import Note
        >>> from backend.model.lstm import MelodyCorrectorLSTM
        >>> m = Melody([Note(0, 5, NoteDuration.QUARTER)], name="t")
        >>> case = qualitative_case(MelodyCorrectorLSTM(), m, m)
        >>> "predicted_notes" in case
        True
    """
    predicted = correct_melody(model, noisy, max_len=max(len(clean.notes) + 4, 8))
    return {
        "name": clean.name,
        "original_notes": melody_summary(clean),
        "noisy_notes": melody_summary(noisy),
        "predicted_notes": melody_summary(predicted),
        "generated_rtttl": melody_to_rtttl(predicted),
        "reference_rtttl": melody_to_rtttl(clean),
    }


def save_qualitative_eval(model, pairs: list[tuple[Melody, Melody]], out_dir: Path) -> list[Path]:
    """Run qualitative_case over every pair and write one JSON file each.

    Example:
        >>> from backend.config import NoteDuration
        >>> from backend.melody import Note
        >>> from backend.model.lstm import MelodyCorrectorLSTM
        >>> m = Melody([Note(0, 5, NoteDuration.QUARTER)], name="t")
        >>> paths = save_qualitative_eval(MelodyCorrectorLSTM(), [(m, m)], Path("/tmp/qual_self_test"))
        >>> len(paths)
        1
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for i, (noisy, clean) in enumerate(pairs):
        case = qualitative_case(model, noisy, clean)
        path = out_dir / f"{clean.name or 'case'}_{i:03d}.json"
        path.write_text(json.dumps(case, indent=2))
        written.append(path)
    return written


if __name__ == "__main__":
    import shutil

    from backend.config import NoteDuration
    from backend.melody import Note
    from backend.model.lstm import MelodyCorrectorLSTM
    from backend.utils.contour import annotate_contour

    notes = [Note(pc % 12, 5, NoteDuration.QUARTER) for pc in range(5)]
    annotate_contour(notes)
    clean = Melody(notes=notes, tempo_bpm=120, name="self_test")
    noisy = Melody(notes=[Note(n.pitch_class, 2, n.duration) for n in notes], tempo_bpm=120, name="self_test")

    out_dir = Path("/tmp/qualitative_eval_self_test")
    model = MelodyCorrectorLSTM()
    paths = save_qualitative_eval(model, [(noisy, clean)], out_dir)

    assert len(paths) == 1 and paths[0].exists()
    case = json.loads(paths[0].read_text())
    assert set(case.keys()) == {"name", "original_notes", "noisy_notes", "predicted_notes",
                                 "generated_rtttl", "reference_rtttl"}
    shutil.rmtree(out_dir, ignore_errors=True)

    print(f"qualitative_eval.py OK — sample case: original={case['original_notes'][:3]}... "
          f"reference_rtttl='{case['reference_rtttl']}'")
