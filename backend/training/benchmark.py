"""
training/benchmark.py

Purpose
-------
Review item #6: "Before training, automatically compare Rule-Based / LSTM /
future Transformer. Do not rely only on training loss." Loads the rule-based
baseline plus any number of named checkpoints, runs evaluate.evaluate_model
against the same held-out pairs for each, and adds an RTTTL-validity check
(every predicted melody must round-trip through the deterministic converter
without error) that pure accuracy numbers can silently miss.

Dependencies
------------
- argparse, pathlib
- backend.config (get_default_config)
- backend.converter (melody_to_rtttl, rtttl_to_melody)
- backend.model.lstm (MelodyCorrectorLSTM)
- backend.model.inference (load_model, correct_melody)
- backend.training.evaluate (evaluate_model, write_results_csv)

Public API
----------
- rtttl_validity_rate() : model, list[Melody] -> float, fraction that serialize + parse cleanly
- run_benchmark()        : dict[name, checkpoint_path|None], pairs -> dict[name, metrics]
- main()                 : CLI entry point

CLI
---
python benchmark.py --checkpoints exp002=backend/checkpoints/exp002_best.pt exp003=backend/checkpoints/exp003_best.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

from backend.config import get_default_config
from backend.converter import melody_to_rtttl, rtttl_to_melody
from backend.melody import Melody
from backend.model.inference import correct_melody, load_model
from backend.model.lstm import MelodyCorrectorLSTM
from backend.training.evaluate import evaluate_model, write_results_csv


def rtttl_validity_rate(model, noisy_melodies: list[Melody]) -> float:
    """Fraction of predictions that serialize to RTTTL and parse back
    without error — a sanity check pure accuracy metrics can miss (e.g. a
    model that predicts a degenerate all-rest melody could still score
    "accurately" on a mostly-rest target).

    Example:
        >>> from backend.config import NoteDuration
        >>> from backend.melody import Note
        >>> model = MelodyCorrectorLSTM()
        >>> m = Melody([Note(0, 5, NoteDuration.QUARTER)])
        >>> 0.0 <= rtttl_validity_rate(model, [m]) <= 1.0
        True
    """
    valid = 0
    for noisy in noisy_melodies:
        try:
            pred = correct_melody(model, noisy, max_len=max(len(noisy.notes) + 4, 8))
            rtttl_to_melody(melody_to_rtttl(pred))
            valid += 1
        except Exception:
            pass
    return valid / max(len(noisy_melodies), 1)


def run_benchmark(checkpoints: dict[str, Path | None], pairs: list[tuple[Melody, Melody]]) -> dict[str, dict]:
    """Evaluate the rule-based baseline plus every named checkpoint on the
    same held-out pairs, returning one metrics dict per name.

    Example:
        >>> from backend.config import NoteDuration
        >>> from backend.melody import Note
        >>> m = Melody([Note(0, 5, NoteDuration.QUARTER)])
        >>> results = run_benchmark({"untrained": None}, [(m, m)])
        >>> "untrained" in results
        True
    """
    cfg = get_default_config()
    results: dict[str, dict] = {}
    for name, ckpt_path in checkpoints.items():
        model = load_model(ckpt_path, cfg) if ckpt_path else MelodyCorrectorLSTM(cfg.model)
        model.eval()

        metrics = evaluate_model(model, pairs)
        metrics["rtttl_validity_rate"] = rtttl_validity_rate(model, [noisy for noisy, _ in pairs])
        results[name] = metrics
    return results


def _print_table(results: dict[str, dict]) -> None:
    metrics = ["ai_note_accuracy", "ai_duration_accuracy", "ai_contour_accuracy",
               "ai_levenshtein", "rtttl_validity_rate", "model_size_params"]
    header = f"{'model':<16}" + "".join(f"{m:>20}" for m in metrics)
    print(header)
    for name, m in results.items():
        row = f"{name:<16}" + "".join(f"{m[metric]:>20.3f}" for metric in metrics)
        print(row)
    # rule-based numbers are identical across every run (same baseline), print once
    rb = next(iter(results.values()))
    print(f"\n{'rule_based':<16}note={rb['rule_based_note_accuracy']:.3f}  "
          f"duration={rb['rule_based_duration_accuracy']:.3f}  "
          f"contour={rb['rule_based_contour_accuracy']:.3f}  "
          f"levenshtein={rb['rule_based_levenshtein']:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark rule-based vs one or more trained checkpoints.")
    parser.add_argument("--checkpoints", nargs="*", default=[],
                         help="name=path pairs, e.g. exp002=backend/checkpoints/exp002_best.pt")
    parser.add_argument("--results-csv", type=Path, default=Path("experiments/results.csv"))
    args = parser.parse_args()

    checkpoints: dict[str, Path | None] = {"untrained_lstm": None}
    for item in args.checkpoints:
        name, path = item.split("=", 1)
        checkpoints[name] = Path(path)

    # In production, `pairs` would come from a held-out split of datasets/processed/;
    # this CLI's job is the comparison logic, not dataset loading.
    raise SystemExit(
        "Wire up `pairs` from your processed dataset before running for real — "
        "see the __main__ self-test below for the expected (noisy, clean) Melody format."
    )


if __name__ == "__main__":
    import sys

    from backend.config import NoteDuration
    from backend.melody import Note
    from backend.utils.contour import annotate_contour

    if len(sys.argv) > 1:
        main()
    else:
        notes = [Note(pc % 12, 5, NoteDuration.QUARTER) for pc in range(6)]
        annotate_contour(notes)
        clean = Melody(notes=notes, tempo_bpm=120, name="self_test")
        noisy = Melody(notes=[Note(n.pitch_class, 2, n.duration) for n in notes], tempo_bpm=120, name="self_test")

        results = run_benchmark({"untrained_lstm": None}, [(noisy, clean)])
        assert "untrained_lstm" in results
        assert 0.0 <= results["untrained_lstm"]["rtttl_validity_rate"] <= 1.0

        _print_table(results)
        write_results_csv(results["untrained_lstm"], Path("/tmp/benchmark_self_test.csv"), "self_test")

        print("\nbenchmark.py OK — rule-based + untrained-LSTM comparison ran end to end")
