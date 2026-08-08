"""
training/evaluate.py

Purpose
-------
CLI evaluation stage: scores the trained model against held-out melodies on
note/duration/contour accuracy, token-sequence Levenshtein distance,
inference time, and model size — and compares those numbers against a
zero-learning "rule-based" baseline (quantization only, no correction) to
show what the AI model actually buys you.

Dependencies
------------
- time, csv, pathlib
- torch
- backend.melody (Melody)
- backend.model.inference (correct_melody)
- backend.utils.quantization (quantize_octave)
- backend.tokenizer (encode_melody)

Public API
----------
- levenshtein_distance() : list -> list -> int, generic edit distance (no external dep)
- note_accuracy()         : Melody, Melody -> float
- duration_accuracy()     : Melody, Melody -> float
- contour_accuracy()      : Melody, Melody -> float
- rule_based_correct()    : Melody -> Melody, zero-learning baseline
- evaluate_model()        : model, list[(noisy, clean)] -> dict of aggregate metrics
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import torch

from backend.melody import Melody
from backend.model.inference import correct_melody
from backend.tokenizer import encode_melody
from backend.utils.quantization import quantize_octave


def levenshtein_distance(a: list, b: list) -> int:
    """Classic O(len(a)*len(b)) edit distance between two token sequences.

    Example:
        >>> levenshtein_distance([1, 2, 3], [1, 3])
        1
    """
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, y in enumerate(b, start=1):
            cost = 0 if x == y else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def _aligned_accuracy(pred: list, target: list) -> float:
    """Position-wise accuracy over the overlapping prefix length."""
    n = min(len(pred), len(target))
    if n == 0:
        return 0.0
    return sum(p == t for p, t in zip(pred[:n], target[:n])) / len(target)


def note_accuracy(pred: Melody, target: Melody) -> float:
    """Fraction of target notes whose pitch class the prediction matches.

    Example:
        >>> from backend.config import NoteDuration
        >>> from backend.melody import Note
        >>> a = Melody([Note(0, 5, NoteDuration.QUARTER)])
        >>> note_accuracy(a, a)
        1.0
    """
    return _aligned_accuracy([n.pitch_class for n in pred.notes], [n.pitch_class for n in target.notes])


def duration_accuracy(pred: Melody, target: Melody) -> float:
    """Fraction of target notes whose duration the prediction matches."""
    return _aligned_accuracy([n.duration for n in pred.notes], [n.duration for n in target.notes])


def contour_accuracy(pred: Melody, target: Melody) -> float:
    """Fraction of target notes whose contour the prediction matches."""
    return _aligned_accuracy([n.contour for n in pred.notes], [n.contour for n in target.notes])


def rule_based_correct(noisy: Melody) -> Melody:
    """Zero-learning baseline: re-quantize octaves only, otherwise pass the
    noisy melody straight through. This is the floor the AI model must beat.

    Example:
        >>> from backend.config import NoteDuration
        >>> from backend.melody import Note
        >>> m = Melody([Note(0, 2, NoteDuration.QUARTER)])
        >>> rule_based_correct(m).notes[0].octave
        4
    """
    corrected = Melody(notes=[n for n in noisy.notes], tempo_bpm=noisy.tempo_bpm, name=noisy.name)
    for note in corrected.notes:
        note.octave = quantize_octave(note.octave)
    return corrected


def evaluate_model(model, pairs: list[tuple[Melody, Melody]]) -> dict[str, float]:
    """Run both the AI model and the rule-based baseline over held-out pairs,
    returning aggregate metrics for each plus model size / inference speed.

    Example:
        >>> from backend.model.lstm import MelodyCorrectorLSTM
        >>> from backend.config import NoteDuration
        >>> from backend.melody import Note
        >>> m = Melody([Note(0, 5, NoteDuration.QUARTER)])
        >>> metrics = evaluate_model(MelodyCorrectorLSTM(), [(m, m)])
        >>> "ai_note_accuracy" in metrics
        True
    """
    ai_notes, ai_durs, ai_contours, ai_lev, ai_times = [], [], [], [], []
    rb_notes, rb_durs, rb_contours, rb_lev = [], [], [], []

    for noisy, clean in pairs:
        target_pitches = [n.pitch_class for n in clean.notes]

        start = time.perf_counter()
        ai_pred = correct_melody(model, noisy, max_len=max(len(clean.notes) + 4, 8))
        ai_times.append(time.perf_counter() - start)

        rb_pred = rule_based_correct(noisy)

        ai_notes.append(note_accuracy(ai_pred, clean))
        ai_durs.append(duration_accuracy(ai_pred, clean))
        ai_contours.append(contour_accuracy(ai_pred, clean))
        ai_lev.append(levenshtein_distance([n.pitch_class for n in ai_pred.notes], target_pitches))

        rb_notes.append(note_accuracy(rb_pred, clean))
        rb_durs.append(duration_accuracy(rb_pred, clean))
        rb_contours.append(contour_accuracy(rb_pred, clean))
        rb_lev.append(levenshtein_distance([n.pitch_class for n in rb_pred.notes], target_pitches))

    n_params = sum(p.numel() for p in model.parameters())
    avg = lambda xs: sum(xs) / max(len(xs), 1)

    return {
        "ai_note_accuracy": avg(ai_notes), "ai_duration_accuracy": avg(ai_durs),
        "ai_contour_accuracy": avg(ai_contours), "ai_levenshtein": avg(ai_lev),
        "ai_inference_seconds": avg(ai_times), "model_size_params": n_params,
        "rule_based_note_accuracy": avg(rb_notes), "rule_based_duration_accuracy": avg(rb_durs),
        "rule_based_contour_accuracy": avg(rb_contours), "rule_based_levenshtein": avg(rb_lev),
    }


def write_results_csv(metrics: dict[str, float], out_path: Path, exp_name: str) -> None:
    """Append one row of metrics to experiments/results.csv."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not out_path.exists()
    with out_path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["experiment", *metrics.keys()])
        if is_new:
            writer.writeheader()
        writer.writerow({"experiment": exp_name, **metrics})


if __name__ == "__main__":
    import shutil
    import tempfile

    from backend.config import NoteDuration
    from backend.melody import Note
    from backend.model.lstm import MelodyCorrectorLSTM
    from backend.utils.contour import annotate_contour

    torch.manual_seed(0)
    assert levenshtein_distance([1, 2, 3], [1, 3]) == 1
    assert levenshtein_distance([], [1, 2]) == 2

    notes = [Note(pc % 12, 5, NoteDuration.QUARTER) for pc in range(5)]
    annotate_contour(notes)
    clean = Melody(notes=notes, tempo_bpm=120, name="self_test")
    noisy = Melody(notes=[Note(n.pitch_class, 2, n.duration) for n in notes], tempo_bpm=120, name="self_test")

    model = MelodyCorrectorLSTM()
    metrics = evaluate_model(model, [(noisy, clean)])
    assert 0.0 <= metrics["ai_note_accuracy"] <= 1.0
    assert metrics["rule_based_note_accuracy"] == 1.0  # octave-only noise, pitch class untouched
    assert metrics["model_size_params"] > 0

    with tempfile.TemporaryDirectory() as tmp:
        csv_path = Path(tmp) / "results.csv"
        write_results_csv(metrics, csv_path, exp_name="self_test")
        assert csv_path.exists()
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"evaluate.py OK — ai_note_acc={metrics['ai_note_accuracy']:.2f} "
          f"rule_based_note_acc={metrics['rule_based_note_accuracy']:.2f} "
          f"params={metrics['model_size_params']:,}")
