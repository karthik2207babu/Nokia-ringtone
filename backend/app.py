"""
app.py

Purpose
-------
Thin FastAPI wrapper around pipeline.mp4_to_rtttl: accepts an uploaded media
file, runs the full pipeline, and returns the resulting RTTTL string. On
failure, returns a structured JSON body naming exactly which stage failed
(upload / audio_extraction / pitch_detection / feature_extraction /
model_inference / rtttl_conversion) instead of an opaque 500, per review
item #2. This is the only module that knows about HTTP — everything else
stays a plain, independently-testable function.

Dependencies
------------
- fastapi, uvicorn, python-multipart
- backend.config (get_default_config)
- backend.errors (PipelineError, PipelineStage)
- backend.pipeline (mp4_to_rtttl)

Public API
----------
- app             : FastAPI instance
- POST /convert    : multipart file upload -> {"rtttl": str}
                      on failure -> 422 {"stage": str, "message": str, "details": str}
- GET  /health     : liveness check

CLI
---
python app.py  (or: uvicorn backend.app:app --reload)
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.config import get_default_config
from backend.errors import PipelineError, PipelineStage
from backend.pipeline import mp4_to_rtttl

app = FastAPI(title="Nokia Melody AI", version="1.0")

# CORS is wide open here because this API is meant to be called from a
# frontend served on a different port during local development (review item
# #1 — Live Server on :5500 talking to uvicorn on :8000). Tighten
# allow_origins for a real deployment.
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_cfg = get_default_config()
_CHECKPOINT = _cfg.paths.checkpoints_dir / "best.pt"


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness check for deployment probes."""
    return {"status": "ok"}


@app.post("/convert", response_model=None)
async def convert(file: UploadFile = File(...)) -> dict[str, str] | JSONResponse:
    """Accept an uploaded MP4/audio file and return its RTTTL melody.

    Runs the full pipeline: audio extraction -> pitch detection -> feature
    extraction -> AI melody compression -> deterministic RTTTL serialization.
    """
    if not file.filename:
        error = PipelineError(PipelineStage.UPLOAD, "No file provided", "")
        return JSONResponse(status_code=422, content=error.to_dict())

    suffix = Path(file.filename).suffix or ".mp4"
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
            contents = await file.read()
            if not contents:
                error = PipelineError(PipelineStage.UPLOAD, "Uploaded file is empty", file.filename)
                return JSONResponse(status_code=422, content=error.to_dict())
            tmp.write(contents)
            tmp.flush()

            checkpoint = _CHECKPOINT if _CHECKPOINT.exists() else None
            rtttl = mp4_to_rtttl(Path(tmp.name), checkpoint_path=checkpoint, name=Path(file.filename).stem)
    except PipelineError as exc:
        return JSONResponse(status_code=422, content=exc.to_dict())
    except Exception as exc:  # noqa: BLE001 — last-resort catch-all, still structured
        error = PipelineError(PipelineStage.UPLOAD, "Unexpected server error", str(exc))
        return JSONResponse(status_code=500, content=error.to_dict())

    return {"rtttl": rtttl}


if __name__ == "__main__":
    import subprocess

    from fastapi.testclient import TestClient

    client = TestClient(app)

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json() == {"status": "ok"}

    with tempfile.TemporaryDirectory() as tmp:
        wav_path = Path(tmp) / "self_test.wav"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
             "-ar", "22050", str(wav_path)],
            check=True,
        )
        with wav_path.open("rb") as f:
            convert_resp = client.post("/convert", files={"file": ("self_test.wav", f, "audio/wav")})

    assert convert_resp.status_code == 200, convert_resp.text
    assert "rtttl" in convert_resp.json()

    # Structured-error path: empty upload should come back as a tagged 422, not a raw 500.
    empty_resp = client.post("/convert", files={"file": ("empty.wav", b"", "audio/wav")})
    assert empty_resp.status_code == 422
    assert empty_resp.json()["stage"] == "upload"

    print(f"app.py OK — /health={health_resp.json()}, "
          f"/convert -> {convert_resp.json()}, empty-upload error -> {empty_resp.json()}")
