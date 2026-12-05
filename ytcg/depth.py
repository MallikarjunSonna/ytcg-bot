"""Depth maps for 2.5D camera moves: Depth Anything V2 Small (Apache-2.0, open weights) on CPU via ONNX Runtime.

The map says how near each pixel is (1 = nearest). motion.py moves near pixels more than far ones, so a still
keyframe gets real depth: the hero separates from the sky behind him as the camera moves.
"""
from pathlib import Path

import numpy as np
from PIL import Image

from .config import ROOT

MODEL = ROOT / "models" / "depth-anything-v2-small.onnx"
URL = "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_fp16.onnx"
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_session = None


def _load():
    global _session
    if _session is None:
        if not MODEL.exists():
            import requests
            MODEL.parent.mkdir(parents=True, exist_ok=True)
            tmp = MODEL.with_suffix(".part")
            with requests.get(URL, stream=True, timeout=120) as r:
                r.raise_for_status()
                with tmp.open("wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            tmp.replace(MODEL)
        import onnxruntime as ort
        _session = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    return _session


def estimate(img: Image.Image, short_side: int = 518) -> np.ndarray:
    """Relative nearness in 0..1 at the image's own size, smoothed so moves never tear along fine edges."""
    import cv2

    w, h = img.size
    k = short_side / min(w, h)
    iw, ih = max(14, round(w * k / 14) * 14), max(14, round(h * k / 14) * 14)
    x = np.asarray(img.convert("RGB").resize((iw, ih), Image.BICUBIC), dtype=np.float32) / 255.0
    x = ((x - _MEAN) / _STD).transpose(2, 0, 1)[None]
    sess = _load()
    d = sess.run(None, {sess.get_inputs()[0].name: x})[0][0].astype(np.float32)
    lo, hi = np.percentile(d, 2), np.percentile(d, 98)
    d = np.clip((d - lo) / max(1e-6, hi - lo), 0, 1)
    d = cv2.resize(d, (w, h), interpolation=cv2.INTER_CUBIC)
    blur = max(3, (min(w, h) // 60) | 1)
    return np.clip(cv2.GaussianBlur(d, (blur, blur), 0), 0, 1)
