"""
model/lstm.py

Purpose
-------
Version 1 melody-compression model: a bidirectional-LSTM encoder over the
noisy, factorized token stream, and an attention-driven LSTM decoder that
autoregressively predicts the clean factorized token stream (pitch, duration,
octave, contour per step). Version 2 (Transformer) is deliberately not
implemented until this one is benchmarked, per project spec.

Dependencies
------------
- torch, torch.nn
- backend.config (ModelConfig, get_default_config)
- backend.tokenizer (SPECIAL_TOKENS)

Public API
----------
- MelodyEncoder          : nn.Module, BiLSTM token encoder
- MelodyDecoder           : nn.Module, attention LSTM decoder with factorized output heads
- MelodyCorrectorLSTM     : nn.Module, full encoder-decoder; teacher-forced or greedy forward
"""

from __future__ import annotations

import torch
from torch import nn

from backend.config import ModelConfig, get_default_config
from backend.tokenizer import SPECIAL_TOKENS

_NUM_SPECIAL = len(SPECIAL_TOKENS)


def _vocab_sizes(cfg: ModelConfig) -> dict[str, int]:
    """Total vocab size (categorical classes + special tokens) per factor."""
    return {
        "pitch": cfg.pitch_vocab_size + _NUM_SPECIAL,
        "duration": cfg.duration_vocab_size + _NUM_SPECIAL,
        "octave": cfg.octave_vocab_size + _NUM_SPECIAL,
        "contour": cfg.contour_vocab_size + _NUM_SPECIAL,
    }


class _FactorizedEmbedding(nn.Module):
    """Embeds four factorized token streams plus beat/confidence features."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        vocabs = _vocab_sizes(cfg)
        dim = cfg.embedding_dim
        self.pitch_emb = nn.Embedding(
            vocabs["pitch"], dim, padding_idx=SPECIAL_TOKENS["PAD"]
        )
        self.duration_emb = nn.Embedding(
            vocabs["duration"], dim, padding_idx=SPECIAL_TOKENS["PAD"]
        )
        self.octave_emb = nn.Embedding(
            vocabs["octave"], dim, padding_idx=SPECIAL_TOKENS["PAD"]
        )
        self.contour_emb = nn.Embedding(
            vocabs["contour"], dim, padding_idx=SPECIAL_TOKENS["PAD"]
        )
        self.continuous_proj = nn.Linear(2, dim)
        self.output_dim = dim * 5

    def forward(
        self,
        pitch: torch.Tensor,
        duration: torch.Tensor,
        octave: torch.Tensor,
        contour: torch.Tensor,
        beat_position: torch.Tensor,
        confidence: torch.Tensor,
    ) -> torch.Tensor:
        continuous = self.continuous_proj(
            torch.stack([beat_position, confidence], dim=-1)
        )
        return torch.cat(
            [
                self.pitch_emb(pitch),
                self.duration_emb(duration),
                self.octave_emb(octave),
                self.contour_emb(contour),
                continuous,
            ],
            dim=-1,
        )


class MelodyEncoder(nn.Module):
    """Bidirectional LSTM over the noisy factorized token stream."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.embedding = _FactorizedEmbedding(cfg)
        self.input_proj = nn.Linear(self.embedding.output_dim, cfg.hidden_dim)
        self.lstm = nn.LSTM(
            cfg.hidden_dim,
            cfg.hidden_dim // 2,
            num_layers=cfg.num_lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=cfg.dropout if cfg.num_lstm_layers > 1 else 0.0,
        )
        self.state_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim)

    def forward(
        self,
        pitch: torch.Tensor,
        duration: torch.Tensor,
        octave: torch.Tensor,
        contour: torch.Tensor,
        beat_position: torch.Tensor,
        confidence: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return encoder outputs and initial decoder state."""
        x = self.input_proj(
            self.embedding(
                pitch,
                duration,
                octave,
                contour,
                beat_position,
                confidence,
            )
        )
        outputs, (h_n, c_n) = self.lstm(x)

        num_layers = h_n.shape[0] // 2
        h_last = torch.cat(
            [
                h_n[2 * num_layers - 2],
                h_n[2 * num_layers - 1],
            ],
            dim=-1,
        )
        c_last = torch.cat(
            [
                c_n[2 * num_layers - 2],
                c_n[2 * num_layers - 1],
            ],
            dim=-1,
        )
        return (
            outputs,
            self.state_proj(h_last).unsqueeze(0),
            self.state_proj(c_last).unsqueeze(0),
        )


class MelodyDecoder(nn.Module):
    """Attention LSTM decoder producing one factorized note per step."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.embedding = _FactorizedEmbedding(cfg)
        self.input_proj = nn.Linear(self.embedding.output_dim, cfg.hidden_dim)
        self.lstm_cell = nn.LSTMCell(cfg.hidden_dim, cfg.hidden_dim)
        self.attention = nn.MultiheadAttention(
            cfg.hidden_dim,
            cfg.attention_heads,
            batch_first=True,
        )
        self.combine = nn.Linear(cfg.hidden_dim * 2, cfg.hidden_dim)

        vocabs = _vocab_sizes(cfg)
        self.pitch_head = nn.Linear(cfg.hidden_dim, vocabs["pitch"])
        self.duration_head = nn.Linear(cfg.hidden_dim, vocabs["duration"])
        self.octave_head = nn.Linear(cfg.hidden_dim, vocabs["octave"])
        self.contour_head = nn.Linear(cfg.hidden_dim, vocabs["contour"])

    def step(
        self,
        prev_tokens: dict[str, torch.Tensor],
        prev_beat: torch.Tensor,
        prev_conf: torch.Tensor,
        hidden: torch.Tensor,
        cell: torch.Tensor,
        encoder_outputs: torch.Tensor,
    ) -> tuple[dict, torch.Tensor, torch.Tensor]:
        """Run one decoder timestep."""
        x = self.input_proj(
            self.embedding(
                prev_tokens["pitch"],
                prev_tokens["duration"],
                prev_tokens["octave"],
                prev_tokens["contour"],
                prev_beat,
                prev_conf,
            )
        )
        hidden, cell = self.lstm_cell(x, (hidden, cell))

        query = hidden.unsqueeze(1)
        context, _ = self.attention(
            query,
            encoder_outputs,
            encoder_outputs,
            need_weights=False,
        )
        fused = torch.tanh(
            self.combine(
                torch.cat([hidden, context.squeeze(1)], dim=-1)
            )
        )

        logits = {
            "pitch": self.pitch_head(fused),
            "duration": self.duration_head(fused),
            "octave": self.octave_head(fused),
            "contour": self.contour_head(fused),
        }
        return logits, hidden, cell


class MelodyCorrectorLSTM(nn.Module):
    """Full BiLSTM-encoder / attention-decoder melody-correction model."""

    def __init__(self, cfg: ModelConfig | None = None):
        super().__init__()
        self.cfg = cfg or get_default_config().model
        self.max_melody_notes = get_default_config().nokia.max_melody_notes
        self.encoder = MelodyEncoder(self.cfg)
        self.decoder = MelodyDecoder(self.cfg)

    def forward(
        self,
        noisy: dict[str, torch.Tensor],
        clean: dict[str, torch.Tensor] | None = None,
        max_len: int = 64,
    ) -> dict[str, torch.Tensor]:
        """Teacher-forced training or greedy inference.

        The maximum sequence length is checked explicitly because attention and
        autoregressive decoding can become prohibitively expensive for long
        inputs. Training data is expected to respect the Nokia 64-note cap.
        """
        noisy_len = noisy["pitch_class"].shape[1]
        if noisy_len > self.max_melody_notes:
            raise ValueError(
                f"Noisy sequence length {noisy_len} exceeds the "
                f"maximum of {self.max_melody_notes}."
            )

        encoder_outputs, hidden, cell = self.encoder(
            noisy["pitch_class"],
            noisy["duration"],
            noisy["octave"],
            noisy["contour"],
            noisy["beat_position"],
            noisy["confidence"],
        )
        hidden, cell = hidden.squeeze(0), cell.squeeze(0)

        batch_size = encoder_outputs.shape[0]
        device = encoder_outputs.device

        if clean is not None:
            steps = clean["pitch_class"].shape[1]
            if steps > self.max_melody_notes:
                raise ValueError(
                    f"Clean sequence length {steps} exceeds the "
                    f"maximum of {self.max_melody_notes}."
                )
        else:
            steps = min(max_len, self.max_melody_notes)

        bos = lambda: torch.full(
            (batch_size,),
            SPECIAL_TOKENS["BOS"],
            dtype=torch.long,
            device=device,
        )
        prev = {
            "pitch": bos(),
            "duration": bos(),
            "octave": bos(),
            "contour": bos(),
        }
        prev_beat = torch.zeros(batch_size, device=device)
        prev_conf = torch.ones(batch_size, device=device)

        all_logits: dict[str, list[torch.Tensor]] = {
            k: [] for k in ("pitch", "duration", "octave", "contour")
        }

        for t in range(steps):
            logits, hidden, cell = self.decoder.step(
                prev,
                prev_beat,
                prev_conf,
                hidden,
                cell,
                encoder_outputs,
            )

            for k in all_logits:
                all_logits[k].append(logits[k])

            if clean is not None:
                prev = {
                    "pitch": clean["pitch_class"][:, t],
                    "duration": clean["duration"][:, t],
                    "octave": clean["octave"][:, t],
                    "contour": clean["contour"][:, t],
                }
                prev_beat = clean["beat_position"][:, t]
                prev_conf = clean["confidence"][:, t]
            else:
                prev = {
                    k: torch.argmax(logits[k], dim=-1)
                    for k in ("pitch", "duration", "octave", "contour")
                }
                prev_beat = torch.full(
                    (batch_size,),
                    t / max(steps, 1),
                    device=device,
                )
                prev_conf = torch.ones(batch_size, device=device)

        return {k: torch.stack(v, dim=1) for k, v in all_logits.items()}


if __name__ == "__main__":
    torch.manual_seed(0)
    cfg = get_default_config().model
    model = MelodyCorrectorLSTM(cfg)

    batch, seq_len = 2, 5
    dummy = lambda vocab: torch.randint(
        _NUM_SPECIAL,
        vocab + _NUM_SPECIAL,
        (batch, seq_len),
    )
    noisy = {
        "pitch_class": dummy(cfg.pitch_vocab_size),
        "duration": dummy(cfg.duration_vocab_size),
        "octave": dummy(cfg.octave_vocab_size),
        "contour": dummy(cfg.contour_vocab_size),
        "beat_position": torch.rand(batch, seq_len),
        "confidence": torch.rand(batch, seq_len),
    }
    clean = {k: v.clone() for k, v in noisy.items()}

    train_out = model(noisy, clean)
    assert train_out["pitch"].shape == (
        batch,
        seq_len,
        cfg.pitch_vocab_size + _NUM_SPECIAL,
    )

    model.eval()
    with torch.inference_mode():
        infer_out = model(noisy, clean=None, max_len=4)
    assert infer_out["pitch"].shape[:2] == (batch, 4)

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"lstm.py OK — {n_params:,} params, "
        f"train logits {train_out['pitch'].shape}, "
        f"greedy-decode logits {infer_out['pitch'].shape}"
    )