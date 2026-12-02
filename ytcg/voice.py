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
    name = v.get("engine", "kokoro")
    engine = _kokoro(cfg) if name == "kokoro" else None
    chunks, durations, sr = [], [], 24000
    for scene in scenes:
        text = scene["text"]
        if v.get("lang") == "hi":  # captions show "1941"; the narrator says "उन्नीस सौ इकतालीस"
            from .hindi_numbers import spell_numbers
            text = spell_numbers(text)
        if engine is not None:
            samples, sr = engine.create(
                text, voice=v["voice"], speed=speed or v["speed"], lang=v["lang"]
            )
        else:  # other open-source engines (e.g. Veena via llama.cpp); heavy deps load only here
            try:
                from .tts_engines import synth
                samples, sr = synth(name, text, v, speed or v["speed"])
                samples = np.asarray(samples, dtype=np.float32)
            except Exception as e:
                if not v.get("fallback"):
                    raise
                # Never miss a day: the whole video switches to the backup voice (one narrator per video)
                print(f"    Voice engine '{name}' failed ({e}); using backup voice {v['fallback']['voice']}")
                return narrate({**cfg, "voice": {**v, **v["fallback"], "fallback": None}}, scenes, out_wav, speed)
        gap = np.zeros(int(sr * v.get("gap", GAP_SECONDS)), dtype=samples.dtype)
        chunks += [samples, gap]
        durations.append((len(samples) + len(gap)) / sr)
    sf.write(str(out_wav), np.concatenate(chunks), sr)
    return durations
