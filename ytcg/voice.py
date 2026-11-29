"""Narration with Kokoro (open-source TTS, runs on CPU)."""
import numpy as np
import soundfile as sf
from kokoro_onnx import Kokoro

from .config import resolve

GAP_SECONDS = 0.18

_engine = None


def _kokoro(cfg: dict) -> Kokoro:
    global _engine
    if _engine is None:
        v = cfg["voice"]
        _engine = Kokoro(str(resolve(v["model_path"])), str(resolve(v["voices_path"])))
    return _engine


def narrate(cfg: dict, scenes: list[dict], out_wav, speed: float | None = None) -> list[float]:
    """Synthesize every scene, write one WAV, and return each scene's duration in seconds."""
    v = cfg["voice"]
    engine = _kokoro(cfg)
    chunks, durations, sr = [], [], 24000
    for scene in scenes:
        samples, sr = engine.create(
            scene["text"], voice=v["voice"], speed=speed or v["speed"], lang=v["lang"]
        )
        gap = np.zeros(int(sr * GAP_SECONDS), dtype=samples.dtype)
        chunks += [samples, gap]
        durations.append((len(samples) + len(gap)) / sr)
    sf.write(str(out_wav), np.concatenate(chunks), sr)
    return durations
