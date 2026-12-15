"""Persistent Hot-VRAM FastAPI GPU Inference Worker for Live `gad_hybrid` Vectorization.

Runs on Colab GPU (`127.0.0.1:8765`), pre-loading DeepLSD, Involution (`ResNextUNetLarge` +
`SceneGraphVectorModel`), and RapidOCR (PP-OCRv4) once into VRAM so every live Image/PDF -> DXF
request executes with zero cold-start overhead (~10-15s on 1024x768, ~75-100s on 30-tile views).
"""

from __future__ import annotations

import os
import time
import traceback
from typing import Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from gad_hybrid.config import HybridConfig
from gad_hybrid.pipeline import GadHybridPipeline

app = FastAPI(title="gad_hybrid Live GPU Worker")
PIPE: Optional[GadHybridPipeline] = None


class VectorizeRequest(BaseModel):
    image_path: str
    out_dir: str
    stem: Optional[str] = None
    force_track: Optional[str] = None
    ocr_engine: str = "rapidocr"


@app.on_event("startup")
def _warmup_models() -> None:
    global PIPE
    t0 = time.time()
    cfg = HybridConfig(
        repos_root=os.environ.get("GAD_REPOS_ROOT", "/content/gad_prod/repos"),
        ocr_engine="rapidocr",
        export_html_viewer=False,  # Local demo app builds interactive viewer live from the returned DXF!
        render_qc_boards=True,
    )
    PIPE = GadHybridPipeline(cfg)
    # Pre-load DeepLSD & Involution into GPU VRAM immediately so first live demo click has ZERO cold start!
    PIPE._deeplsd._load()
    PIPE._inv._load()
    print(f">>> [gpu_server] ALL GPU MODELS WARM IN VRAM ({time.time() - t0:.1f}s) <<<", flush=True)


@app.get("/health")
def health():
    return {"status": "ok", "models_warm": PIPE is not None}


@app.post("/vectorize")
def vectorize(req: VectorizeRequest):
    if PIPE is None:
        raise HTTPException(status_code=503, detail="GPU worker still warming up")
    if not os.path.exists(req.image_path):
        raise HTTPException(status_code=404, detail=f"Image not found: {req.image_path}")
    try:
        PIPE.cfg.force_track = req.force_track
        PIPE.cfg.ocr_engine = req.ocr_engine
        rep = PIPE.run_image(req.image_path, req.out_dir, stem=req.stem)
        return rep
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc))


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("GAD_GPU_PORT", "8765")), log_level="info")
