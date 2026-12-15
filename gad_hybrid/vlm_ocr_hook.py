"""Optional VLM / GLM-OCR / Qwen-VL Drawing Reader (`vlm_ocr_hook.py`).

Complements fast pixel-accurate word-box OCR (RapidOCR PP-OCRv4) for dense engineering
prose blocks on full A1 railway bridge GAD sheets:
  - General Notes paragraphs
  - Title Block metadata (Drawing No., Bridge Span, Gauge, Loading Standard, Scale)
  - Reinforcement / Steel Schedule Tables

Supports two backends cleanly:
  1. `openai_vlm`: Calls any OpenAI-compatible Vision-Language endpoint (e.g., local Colab
     `Qwen3-VL-4B-Instruct` bridge on `http://127.0.0.1:18001/v1`).
  2. `glm_ocr_hf`: Loads HuggingFace `zai-org/GLM-OCR` via `transformers` on GPU when requested.
"""

from __future__ import annotations

import base64
import json
import urllib.request
from typing import Dict, Optional

import cv2
import numpy as np


def _encode_image_b64(bgr: np.ndarray, max_dim: int = 1600) -> str:
    H, W = bgr.shape[:2]
    if max(H, W) > max_dim:
        sc = max_dim / max(H, W)
        bgr = cv2.resize(bgr, (int(W * sc), int(H * sc)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""


def read_drawing_block_openai_vlm(
    bgr: np.ndarray,
    endpoint_url: str = "http://127.0.0.1:18001/v1",
    model: str = "Qwen/Qwen3-VL-4B-Instruct",
    prompt: str = (
        "Transcribe all technical text, drawing numbers, dimensions (in mm), bridge span/gauge details, "
        "and engineering notes from this railway bridge drawing region verbatim. Return clean structured JSON "
        "with keys: title, drawing_no, scale, dimensions_mm, notes_lines."
    ),
    timeout_sec: int = 45,
) -> Dict:
    """Query an OpenAI-compatible Qwen-VL / VLM server for high-accuracy engineering text reading."""
    b64 = _encode_image_b64(bgr)
    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 1024,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            }
        ],
    }
    url = endpoint_url.rstrip("/") + "/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    content = raw["choices"][0]["message"]["content"]
    return {"backend": "openai_vlm", "model": model, "raw_text": content}


def read_drawing_block_glm_ocr(
    bgr: np.ndarray,
    model_id: str = "zai-org/GLM-OCR",
    device: str = "cuda",
) -> Dict:
    """Run HuggingFace GLM-OCR on a cropped drawing notes / title-block / table region."""
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pil_im = Image.fromarray(rgb)
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32, trust_remote_code=True
    ).to(device)
    messages = [{"role": "user", "content": [{"type": "image", "image": pil_im}, {"type": "text", "text": "Text Recognition:"}]}]
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
    ).to(device)
    with torch.no_grad():
        gen_ids = model.generate(**inputs, max_new_tokens=1024)
    text = processor.decode(gen_ids[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
    return {"backend": "glm_ocr_hf", "model": model_id, "raw_text": text.strip()}
