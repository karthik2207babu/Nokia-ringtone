"""
config.py

Purpose
-------
Centralized, typed configuration for the Nokia Melody AI pipeline: filesystem
paths, audio processing parameters, Nokia RTTTL hardware constraints, and
model/training hyperparameters. Every other module imports from here instead
of hardcoding values.

Dependencies
------------
- pathlib   (stdlib)
- dataclasses (stdlib)
- enum      (stdlib)

Public API
----------
- NoteDuration        : Enum of RTTTL-legal note durations
- NokiaConstraints     : dataclass, hardware limits (octave/tempo range, durations)
- PathConfig           : dataclass, all filesystem paths (datasets, checkpoints, logs)
- AudioConfig          : dataclass, audio extraction / pitch-detection parameters
- ModelConfig          : dataclass, LSTM + attention architecture hyperparameters
- TrainingConfig       : dataclass, optimizer / scheduler / training-loop hyperparameters
- Config               : aggregate dataclass combining the above
- get_default_config() : -> Config, single source of truth for defaults
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path


class NoteDuration(Enum):
    """Legal RTTTL note durations, expressed as denominators of a whole note."""

    WHOLE = 1
    HALF = 2
    QUARTER = 4
    EIGHTH = 8
    SIXTEENTH = 16
    THIRTY_SECOND = 32


@dataclass(frozen=True)
class NokiaConstraints:
    """Hardware constraints of classic Nokia RTTTL ringtones."""

    min_octave: int = 4
    max_octave: int = 7
    min_tempo: int = 25
    max_tempo: int = 900
    default_tempo: int = 125
    default_octave: int = 6
    legal_durations: tuple[NoteDuration, ...] = tuple(NoteDuration)
    max_melody_notes: int = 64

    def is_valid_octave(self, octave: int) -> bool:
        """Check whether an octave falls within Nokia hardware range."""
        return self.min_octave <= octave <= self.max_octave


@dataclass(frozen=True)
class PathConfig:
    """Filesystem layout for raw data, processed data, checkpoints, and logs."""

    project_root: Path = Path(__file__).resolve().parent.parent
    raw_data_dir: Path = field(init=False)
    processed_data_dir: Path = field(init=False)
    checkpoints_dir: Path = field(init=False)
    logs_dir: Path = field(init=False)
    experiments_dir: Path = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "raw_data_dir",
            self.project_root / "datasets" / "raw",
        )
        object.__setattr__(
            self,
            "processed_data_dir",
            self.project_root / "datasets" / "processed",
        )
        object.__setattr__(
            self,
            "checkpoints_dir",
            self.project_root / "backend" / "checkpoints",
        )
        object.__setattr__(
            self,
            "logs_dir",
            self.project_root / "backend" / "logs",
        )
        object.__setattr__(
            self,
            "experiments_dir",
            self.project_root / "experiments",
        )

    def ensure_dirs(self) -> None:
        """Create all configured directories if they do not already exist."""
        for d in (
            self.raw_data_dir,
            self.processed_data_dir,
            self.checkpoints_dir,
            self.logs_dir,
            self.experiments_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class AudioConfig:
    """Parameters for audio extraction and pitch detection."""

    sample_rate: int = 22050
    hop_length: int = 512
    frame_length: int = 2048
    fmin_hz: float = 65.4
    fmax_hz: float = 2093.0
    silence_threshold_db: float = -40.0
    pitch_extractor: str = "autocorrelation"


@dataclass(frozen=True)
class ModelConfig:
    """Bidirectional LSTM + attention architecture hyperparameters (v1)."""

    pitch_vocab_size: int = 12
    duration_vocab_size: int = len(NoteDuration)
    octave_vocab_size: int = 4
    contour_vocab_size: int = 3
    embedding_dim: int = 64
    hidden_dim: int = 128
    num_lstm_layers: int = 2
    attention_heads: int = 4
    dropout: float = 0.2


@dataclass(frozen=True)
class TrainingConfig:
    """Optimizer, scheduler, and training-loop hyperparameters."""

    # Reduced from 32 because the decoder performs attention at every output
    # timestep and memory scales with the padded sequence length in a batch.
    batch_size: int = 2
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    max_epochs: int = 100
    grad_clip_norm: float = 1.0
    early_stopping_patience: int = 10
    lr_scheduler_patience: int = 5
    lr_scheduler_factor: float = 0.5
    mixed_precision: bool = True
    random_seed: int = 42
    checkpoint_every_n_epochs: int = 1


@dataclass(frozen=True)
class Config:
    """Aggregate dataclass injected into every pipeline stage."""

    paths: PathConfig = field(default_factory=PathConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    nokia: NokiaConstraints = field(default_factory=NokiaConstraints)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)


def get_default_config() -> Config:
    """Return the single source of truth for project defaults."""
    return Config()


if __name__ == "__main__":
    cfg = get_default_config()
    assert cfg.nokia.is_valid_octave(cfg.nokia.default_octave)
    assert cfg.model.duration_vocab_size == 6
    assert cfg.training.random_seed == 42
    assert cfg.training.batch_size == 2

    cfg.paths.ensure_dirs()
    print(f"config.py OK — project root: {cfg.paths.project_root}")
    print(
        f"Nokia range: octave [{cfg.nokia.min_octave}-{cfg.nokia.max_octave}], "
        f"tempo [{cfg.nokia.min_tempo}-{cfg.nokia.max_tempo}] bpm"
    )
    print(f"Max melody notes: {cfg.nokia.max_melody_notes}")
    print(f"Training batch size: {cfg.training.batch_size}")