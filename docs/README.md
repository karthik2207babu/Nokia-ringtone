# Nokia Melody AI

Compresses modern music into authentic, playable Nokia RTTTL ringtones —
not by naive downsampling, but by learning melodic simplification while
keeping interval and contour shape intact.

## How it works

```
MP4 → audio extraction → pitch detection → feature extraction
    → melody representation → AI melody compression → canonical melody
    → RTTTL serializer → frontend
```

Only the musical *reasoning* is learned. RTTTL syntax generation
(`backend/converter.py`) is fully deterministic and rule-based — the model
never touches ringtone syntax directly, and never trains on RTTTL strings.

## Repository layout

```
backend/
  app.py              FastAPI service (POST /convert, structured stage errors)
  pipeline.py         MP4 -> RTTTL orchestration, staged logging + PipelineError
  errors.py           PipelineStage enum + PipelineError (stage/message/details)
  converter.py        deterministic Melody <-> RTTTL
  feature_extractor.py  pitch contour -> annotated Melody
  tokenizer.py        factorized encode/decode
  dataset_builder.py  noisy/clean pair generation -> shards (synthetic + real mix)
  augment.py          10 synthetic noise types for training pairs
  augment_real.py     real pitch-detector round-trip noise (audio synth -> detect)
  config.py           single source of truth for paths/hyperparameters
  melody.py           canonical Note/Melody representation
  model/
    lstm.py           v1: BiLSTM encoder + attention decoder
    inference.py       checkpoint loading + greedy decode
  training/
    preprocess.py      raw MIDI -> tokenized shards
    train.py            training loop (checkpointing w/ metadata, confidence-weighted loss, resume)
    evaluate.py          note/duration/contour accuracy, Levenshtein, rule-based comparison
    benchmark.py         rule-based vs multiple checkpoints, RTTTL-validity check
    qualitative_eval.py  original -> noisy -> predicted -> RTTTL JSON dumps
  utils/
    audio.py, midi.py, contour.py, intervals.py, quantization.py
    pitch_extractors.py  swappable Autocorrelation/CREPE/Basic Pitch backends
frontend/             Nokia-phone-styled upload + playback UI, config.js for API URL
datasets/             download scripts (Lakh, MAESTRO, NES-MDB, RTTTL archive)
                       + verify_augmentation_realism.py
experiments/          YAML configs + results.csv + analysis notebook
tests/                pytest suite
```

## Quickstart

**Backend and frontend run as two separate servers — this matters.** The
original bug this repo hit was the frontend (Live Server on `:5500`) posting
to itself instead of to the backend on `:8000`. Fixed via
`frontend/config.js`, which is the single place the API URL lives.

```bash
pip install -r requirements.txt   # torch, fastapi, uvicorn, mido, numpy, pytest

# Terminal 1 — backend
uvicorn backend.app:app --reload --port 8000

# Terminal 2 — frontend (any static file server works; do NOT open index.html via file://,
# the browser will block the upload request)
cd frontend && python3 -m http.server 5500
# open http://127.0.0.1:5500
```

If your backend isn't on `127.0.0.1:8000`, edit `frontend/config.js` (or
create a gitignored `frontend/config.local.js` override) rather than hunting
through `index.html`.

## Training pipeline

```bash
# 1. Get training data
python -m datasets.download_lakh --dest datasets/raw/lakh
# resumable, skips re-download if datasets/raw/lakh/.extracted already exists

# 2. Build tokenized training pairs (optionally blend in real pitch-detector noise,
#    see "Augmentation realism" below)
python -m backend.training.preprocess --raw-dir datasets/raw/lakh --real-fraction 0.2

# 3. Train
python -m backend.training.train --epochs 100

# 4. Benchmark against the rule-based baseline (item #6 — not just training loss)
python -m backend.training.benchmark --checkpoints v1=backend/checkpoints/best.pt

# 5. Inspect specific failures, not just aggregate scores
python -m backend.training.qualitative_eval

# 6. Serve
uvicorn backend.app:app --reload
```

Every module also runs standalone as a self-test:
`python -m backend.<module>`.

## Design principles

- **Deterministic syntax, learned reasoning.** `converter.py` is the only
  RTTTL-aware code in the repo, and it's pure rule-based serialization.
- **Factorized tokens over one large vocabulary.** Pitch, duration, octave,
  and contour are encoded as separate small token streams (`tokenizer.py`).
- **Version 2 (Transformer) is gated.** Per `experiments/exp004_transformer_v1.yaml`,
  it isn't implemented until the v1 BiLSTM is benchmarked.
- **No RTTTL training data.** The Nokia RTTTL Archive is evaluation-only;
  training pairs come from synthetic corruption of Lakh/MAESTRO/NES-MDB
  ground truth (`augment.py`).

## Status

Version 1 (BiLSTM) architecture is implemented and unit-tested end-to-end
(synthetic-data self-tests only — no model has been trained on real data
yet). See `experiments/results.csv` for benchmark results once training runs
complete.

## Known limitations (honest, not swept under the rug)

- **Polyphonic / vocal-dominant real songs.** `AutocorrelationExtractor`
  assumes a roughly monophonic signal. On a real mix (vocals + guitar +
  drums), it will latch onto whichever frequency dominates each frame, not
  necessarily the melody. `backend/utils/pitch_extractors.py` is built so
  CREPE (better on vocals) or Basic Pitch (true polyphonic note
  transcription) can be swapped in via `AudioConfig.pitch_extractor` once
  those optional dependencies are installed — but neither of those is a
  substitute for actual source separation (isolating the lead vocal/melody
  line before pitch detection), which this repo does not yet implement.
  For the stated goal — "a listener should recognize the original song" —
  that's the single biggest lever left unpulled.
- **Augmentation realism is unverified on real audio.**
  `datasets/verify_augmentation_realism.py` compares `augment.py`'s
  synthetic noise against `augment_real.py`'s actual-detector round-trip,
  but the latter renders clean sine-wave audio, not real recordings — so it
  measures the detector's error rate on *clean* signal, not on a noisy real
  mix. Running the same comparison on real MP3s (once source separation
  exists) would be the next step to close this gap.
- **No model has been trained on real data yet.** Every self-test in this
  repo uses synthetic melodies specifically so the plumbing can be verified
  without a multi-hour training run. `experiments/results.csv` is empty
  until someone runs the pipeline in "Training pipeline" above.
