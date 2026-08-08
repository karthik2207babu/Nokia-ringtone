"""
model/inference.py

Purpose
-------
The only place that turns a trained checkpoint into a usable prediction:
loads weights, runs greedy decoding on a single noisy Melody, clamps
predictions to Nokia-legal ranges, and decodes back to a canonical Melody.
Used by pipeline.py (real MP4 inference) and evaluate.py (batch scoring).

Dependencies
------------
- torch
- pathlib
- backend.config (Config, get_default_config)
- backend.melody (Melody)
- backend.model.lstm (MelodyCorrectorLSTM)
- backend.tokenizer (EncodedMelody, SPECIAL_TOKENS, encode_melody, decode_melody)

Public API
----------
- load_model()    : Path, Config -> MelodyCorrectorLSTM (eval mode, weights loaded)
- correct_melody() : MelodyCorrectorLSTM, Melody -> Melody, full noisy -> clean inference
"""

from __future__ import annotations

from pathlib import Path

import torch

from backend.config import Config, get_default_config
from backend.melody import Melody
from backend.model.lstm import MelodyCorrectorLSTM
from backend.tokenizer import SPECIAL_TOKENS, encode_melody, decode_melody
from backend.utils.quantization import quantize_octave


def load_model(checkpoint_path: Path, cfg: Config | None = None, device: str = "cpu") -> MelodyCorrectorLSTM:
    """Instantiate MelodyCorrectorLSTM and load trained weights from a checkpoint.

    Example:
        >>> model = load_model(Path("checkpoint.pt"))  # doctest: +SKIP
    """
    c = cfg or get_default_config()
    model = MelodyCorrectorLSTM(c.model).to(device)
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state["model_state_dict"] if "model_state_dict" in state else state)
    model.eval()
    return model


def _batchify(encoded, device: str) -> dict[str, torch.Tensor]:
    return {
        "pitch_class": encoded.pitch_class.unsqueeze(0).to(device),
        "duration": encoded.duration.unsqueeze(0).to(device),
        "octave": encoded.octave.unsqueeze(0).to(device),
        "contour": encoded.contour.unsqueeze(0).to(device),
        "beat_position": encoded.beat_position.unsqueeze(0).to(device),
        "confidence": encoded.confidence.unsqueeze(0).to(device),
    }


def correct_melody(model: MelodyCorrectorLSTM, noisy_melody: Melody, max_len: int = 64,
                    device: str = "cpu") -> Melody:
    """Run the trained model on a single noisy Melody and decode the cleaned
    prediction back into a canonical Melody, truncating at the first EOS.

    Example:
        >>> model = MelodyCorrectorLSTM()  # untrained, structural check only
        >>> from backend.config import NoteDuration
        >>> from backend.melody import Note
        >>> noisy = Melody([Note(0, 5, NoteDuration.QUARTER)], tempo_bpm=120)
        >>> cleaned = correct_melody(model, noisy, max_len=3)
        >>> isinstance(cleaned, Melody)
        True
    """
    model.eval()
    batch = _batchify(encode_melody(noisy_melody), device)

    with torch.no_grad():
        logits = model(batch, clean=None, max_len=max_len)
        pred_ids = {k: torch.argmax(v, dim=-1).squeeze(0) for k, v in logits.items()}

    length = pred_ids["pitch"].shape[0]
    for i in range(length):
        if int(pred_ids["pitch"][i]) == SPECIAL_TOKENS["EOS"]:
            length = i
            break

    class _Encoded:
        pitch_class = pred_ids["pitch"][:length]
        duration = pred_ids["duration"][:length]
        octave = pred_ids["octave"][:length]
        contour = pred_ids["contour"][:length]
        beat_position = torch.linspace(0, 1, max(length, 1))[:length]
        confidence = torch.ones(length)

        def __len__(self) -> int:
            return length

    cleaned = decode_melody(_Encoded(), tempo_bpm=noisy_melody.tempo_bpm, name=noisy_melody.name)
    # Learned predictions can land outside Nokia hardware limits; clamp
    # deterministically before this Melody ever reaches the RTTTL serializer.
    for note in cleaned.notes:
        note.pitch_class = note.pitch_class % 12
        note.octave = quantize_octave(note.octave)
    return cleaned


if __name__ == "__main__":
    from backend.config import NoteDuration
    from backend.melody import Note

    torch.manual_seed(0)
    model = MelodyCorrectorLSTM()
    noisy = Melody(
        notes=[Note(pc % 12, 5, NoteDuration.QUARTER) for pc in range(6)],
        tempo_bpm=120, name="self_test",
    )

    cleaned = correct_melody(model, noisy, max_len=8)
    assert isinstance(cleaned, Melody)
    assert 0 <= len(cleaned.notes) <= 8
    # NOTE: weights are untrained/random here, so token predictions (and thus
    # decoded octave/pitch values) are structurally valid but musically
    # meaningless — this only checks the inference plumbing runs end to end.

    print(f"inference.py OK — noisy({len(noisy.notes)} notes) -> "
          f"cleaned({len(cleaned.notes)} notes) [untrained weights, structural check]")
