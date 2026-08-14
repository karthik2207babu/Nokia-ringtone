"""
training/train.py

Purpose
-------
CLI training loop for MelodyCorrectorLSTM: loads tokenized shards from
datasets/processed/, trains with teacher forcing + cross-entropy over the
four factorized heads, and handles checkpointing, TensorBoard logging, early
stopping, LR scheduling, mixed precision, deterministic seeding, and
automatic resume from the latest checkpoint.

Dependencies
------------
- torch, torch.utils.tensorboard
- backend.config (get_default_config)
- backend.model.lstm (MelodyCorrectorLSTM)
- backend.tokenizer (SPECIAL_TOKENS)

Public API
----------
- MelodyPairDataset  : Dataset over all .pt shards in a processed dir
- collate_pairs()     : pads a batch of variable-length (noisy, clean) pairs
- train()             : programmatic training entry point, returns best val loss
- main()              : CLI entry point (python -m backend.training.train ...)

CLI
---
python train.py --data-dir datasets/processed --epochs 50 --checkpoint-dir backend/checkpoints
"""




from __future__ import annotations

import argparse
import random
import subprocess
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter

from backend.config import Config, TrainingConfig, get_default_config
from backend.model.lstm import MelodyCorrectorLSTM
from backend.tokenizer import SPECIAL_TOKENS

_FIELDS = (
    "pitch_class",
    "duration",
    "octave",
    "contour",
    "beat_position",
    "confidence",
)


def set_seed(seed: int) -> None:
    """Seed every RNG the training run touches, for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class MelodyPairDataset(Dataset):
    """Loads every shard (*.pt) written by dataset_builder into one flat list
    of (noisy, clean) tensor-dict pairs.
    """

    def __init__(self, data_dir: Path):
        self.pairs: list[dict] = []
        for shard_path in sorted(data_dir.glob("*.pt")):
            self.pairs.extend(torch.load(shard_path, weights_only=False))

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict:
        return self.pairs[idx]


def collate_pairs(
    batch: list[dict],
    max_melody_notes: int = 64,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Right-pad a batch of variable-length pairs and reject overlong samples.

    The model is designed around the Nokia practical maximum of 64 notes.
    Rejecting longer examples here prevents one malformed/oversized sample from
    expanding an entire padded batch and exhausting GPU memory.
    """
    noisy_lengths = [len(item["noisy"]["pitch_class"]) for item in batch]
    clean_lengths = [len(item["clean"]["pitch_class"]) for item in batch]

    if any(length > max_melody_notes for length in noisy_lengths):
        raise ValueError(
            "Noisy melody exceeds the configured maximum of "
            f"{max_melody_notes} notes. Lengths: {noisy_lengths}"
        )

    if any(length > max_melody_notes for length in clean_lengths):
        raise ValueError(
            "Clean melody exceeds the configured maximum of "
            f"{max_melody_notes} notes. Lengths: {clean_lengths}"
        )

    def _pad(side: str) -> dict[str, torch.Tensor]:
        return {
            field: pad_sequence(
                [item[side][field] for item in batch],
                batch_first=True,
                padding_value=(
                    0.0
                    if field in ("beat_position", "confidence")
                    else SPECIAL_TOKENS["PAD"]
                ),
            )
            for field in _FIELDS
        }

    return _pad("noisy"), _pad("clean")


def _factorized_loss(
    logits: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sum of per-factor cross-entropy losses, ignoring PAD positions."""
    key_map = {
        "pitch": "pitch_class",
        "duration": "duration",
        "octave": "octave",
        "contour": "contour",
    }
    loss = torch.tensor(0.0, device=next(iter(logits.values())).device)

    for logit_key, target_key in key_map.items():
        batch_size, seq_len, vocab_size = logits[logit_key].shape
        per_position = nn.functional.cross_entropy(
            logits[logit_key].reshape(-1, vocab_size),
            targets[target_key].reshape(-1),
            ignore_index=SPECIAL_TOKENS["PAD"],
            reduction="none",
        ).view(batch_size, seq_len)

        per_example = per_position.mean(dim=1)
        if sample_weight is not None:
            per_example = per_example * sample_weight
        loss = loss + per_example.mean()

    return loss


def _run_epoch(model, loader, optimizer, scaler, device, training: bool) -> float:
    """Run one train or validation epoch."""
    model.train(training)
    total_loss, n_batches = 0.0, 0

    for noisy, clean in loader:
        noisy = {k: v.to(device, non_blocking=True) for k, v in noisy.items()}
        clean = {k: v.to(device, non_blocking=True) for k, v in clean.items()}

        grad_context = torch.enable_grad() if training else torch.inference_mode()
        with grad_context:
            with torch.autocast(
                device_type="cuda",
                enabled=(device == "cuda" and scaler is not None),
            ):
                logits = model(noisy, clean)

                confidence_weight = (
                    2.0 - noisy["confidence"].mean(dim=1)
                ).clamp(min=1.0)
                loss = _factorized_loss(
                    logits,
                    clean,
                    sample_weight=confidence_weight,
                )

        if training:
            optimizer.zero_grad(set_to_none=True)

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


def _checkpoint_metadata(cfg: Config) -> dict:
    """Everything needed to know how a checkpoint was produced."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            cwd=Path(__file__).resolve().parent,
            check=True,
        ).stdout.strip()
    except Exception:
        commit = "unknown"

    return {
        "git_commit": commit,
        "config": asdict(cfg),
        "tokenizer_version": "v1-factorized",
        "dataset_version": "v1",
        "augmentation_version": "v1-synthetic",
    }


def train(
    data_dir: Path,
    checkpoint_dir: Path,
    cfg: Config | None = None,
    log_dir: Path | None = None,
) -> float:
    """Full training loop. Returns the best validation loss achieved."""
    c = cfg or get_default_config()
    tc: TrainingConfig = c.training
    set_seed(tc.random_seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    dataset = MelodyPairDataset(data_dir)
    if len(dataset) == 0:
        raise ValueError(f"No processed .pt dataset shards found in {data_dir}")

    val_size = max(1, int(0.1 * len(dataset)))
    train_set, val_set = torch.utils.data.random_split(
        dataset,
        [len(dataset) - val_size, val_size],
    )

    collate_fn = lambda batch: collate_pairs(
        batch,
        max_melody_notes=c.nokia.max_melody_notes,
    )

    train_loader = DataLoader(
        train_set,
        batch_size=tc.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        pin_memory=(device == "cuda"),
    )
    val_loader = DataLoader(
        val_set,
        batch_size=tc.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        pin_memory=(device == "cuda"),
    )

    model = MelodyCorrectorLSTM(c.model).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=tc.learning_rate,
        weight_decay=tc.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        patience=tc.lr_scheduler_patience,
        factor=tc.lr_scheduler_factor,
    )

    scaler = (
        torch.amp.GradScaler("cuda")
        if (tc.mixed_precision and device == "cuda")
        else None
    )

    writer = SummaryWriter(log_dir=str(log_dir or c.paths.logs_dir))

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    start_epoch = 0
    best_val_loss = float("inf")
    patience_left = tc.early_stopping_patience

    latest_ckpt = checkpoint_dir / "latest.pt"
    if latest_ckpt.exists():
        print(f"Resuming from checkpoint: {latest_ckpt}")
        state = torch.load(
            latest_ckpt,
            map_location=device,
            weights_only=False,
        )
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        start_epoch = state["epoch"] + 1
        best_val_loss = state["best_val_loss"]

    for epoch in range(start_epoch, tc.max_epochs):
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()

        train_loss = _run_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            device,
            training=True,
        )
        val_loss = _run_epoch(
            model,
            val_loader,
            optimizer,
            scaler,
            device,
            training=False,
        )
        scheduler.step(val_loss)

        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/val", val_loss, epoch)

        if device == "cuda":
            peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
            current_gb = torch.cuda.memory_allocated() / (1024**3)
            print(
                f"epoch {epoch:03d}  train={train_loss:.4f}  "
                f"val={val_loss:.4f}  "
                f"gpu={current_gb:.2f}GB peak={peak_gb:.2f}GB"
            )
        else:
            print(f"epoch {epoch:03d}  train={train_loss:.4f}  val={val_loss:.4f}")

        improved = val_loss < best_val_loss
        best_val_loss = min(best_val_loss, val_loss)
        patience_left = (
            tc.early_stopping_patience if improved else patience_left - 1
        )

        if epoch % tc.checkpoint_every_n_epochs == 0 or improved:
            state = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_loss": best_val_loss,
                "metadata": _checkpoint_metadata(c),
            }
            torch.save(state, latest_ckpt)
            if improved:
                torch.save(state, checkpoint_dir / "best.pt")

        if patience_left <= 0:
            print(
                f"Early stopping at epoch {epoch} "
                f"(no improvement for {tc.early_stopping_patience} epochs)"
            )
            break

    writer.close()
    return best_val_loss


def main() -> None:
    cfg = get_default_config()
    parser = argparse.ArgumentParser(description="Train MelodyCorrectorLSTM.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=cfg.paths.processed_data_dir,
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=cfg.paths.checkpoints_dir,
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=cfg.training.max_epochs,
    )
    args = parser.parse_args()

    cfg = replace(
        cfg,
        training=replace(cfg.training, max_epochs=args.epochs),
    )
    train(args.data_dir, args.checkpoint_dir, cfg)


if __name__ == "__main__":
    import shutil
    import sys
    import tempfile

    from backend.config import NoteDuration
    from backend.dataset_builder import build_dataset
    from backend.melody import Melody, Note
    from backend.utils.contour import annotate_contour

    if len(sys.argv) > 1:
        main()
    else:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir, ckpt_dir = Path(tmp) / "data", Path(tmp) / "ckpt"
            notes = [Note(pc % 12, 5, NoteDuration.QUARTER) for pc in range(6)]
            annotate_contour(notes)
            melody = Melody(notes=notes, tempo_bpm=120, name="self_test")
            build_dataset([melody], data_dir, n_samples=12)

            base_cfg = get_default_config()
            tiny_training = replace(
                base_cfg.training,
                max_epochs=2,
                batch_size=4,
                mixed_precision=False,
            )
            tiny_cfg = replace(base_cfg, training=tiny_training)
            best_loss = train(
                data_dir,
                ckpt_dir,
                tiny_cfg,
                log_dir=Path(tmp) / "logs",
            )

            assert (ckpt_dir / "latest.pt").exists()
            assert (ckpt_dir / "best.pt").exists()
            saved = torch.load(
                ckpt_dir / "best.pt",
                map_location="cpu",
                weights_only=False,
            )
            assert "metadata" in saved and "config" in saved["metadata"]
            assert saved["metadata"]["tokenizer_version"] == "v1-factorized"
            shutil.rmtree(tmp, ignore_errors=True)

        print(f"train.py OK — 2-epoch self-test run, best val loss={best_loss:.4f}")