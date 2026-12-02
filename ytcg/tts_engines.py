"""Pluggable open-source TTS engines (CPU-only) for English and Hindi narration.

    samples, sr = synth("kokoro", text, {"model_path": ..., "voices_path": ..., "voice": "hm_omega", "lang": "hi"}, 1.0)
    samples, sr = synth("parler", text, {"parler_model": "ai4bharat/indic-parler-tts",
                                         "description": "Rohit speaks in a deep, slow, dramatic tone ..."}, 1.0)
    samples, sr = synth("piper", text, {"model_path": "models/hi_IN-rohan-medium.onnx"}, 1.0)
    samples, sr = synth("svara", text, {"gguf_repo": "mradermacher/svara-tts-v1-GGUF",
                                        "gguf_file": "svara-tts-v1.Q4_K_M.gguf",
                                        "speaker": "Hindi (Male)"}, 1.0)
    samples, sr = synth("veena", text, {"gguf_repo": "Mungert/Veena-GGUF",
                                        "gguf_file": "Veena-q4_k_m.gguf", "speaker": "agastya"}, 1.0)

Orpheus-style engines ("orpheus" with voice_cfg["prompt_style"] = "veena" | "svara", or the
aliases "veena" / "svara"): a Llama-3.2-3B GGUF run by llama-cpp-python emits SNAC audio codes,
decoded to 24 kHz by hubertsiuzdak/snac_24khz on CPU. voice_cfg keys:
    gguf_path          local .gguf (resolved against the project root); or instead
    gguf_repo/gguf_file  Hugging Face repo + file, downloaded once into the HF cache
    prompt_style       "veena" (speaker = kavya | agastya | maitri | vinaya) or
                       "svara" (speaker = "Hindi (Male)" | "Hindi (Female)")
    speaker            see above
    emotion            svara only, optional tag appended to each chunk: happy, sad, anger, fear,
                       surprise, clear ...   (written as "<tag>" at the end of the text)
    temperature        default 0.4 veena / 0.75 svara (model-card defaults)
    top_p              default 0.9
    top_k              default 50 (transformers' default, which the model cards rely on)
    repetition_penalty default 1.05 veena / 1.1 svara
    max_tokens         per chunk, default ~ 7 * 1.3 * len(chunk) + 100, capped at 2400
    chunk_chars        split long text at sentence/comma boundaries above this (default 180)
    chunk_gap          seconds of silence between chunks (default 0.12)
    n_threads          llama.cpp threads (default os.cpu_count())
    snac_repo          default "hubertsiuzdak/snac_24khz"
    seed               optional int for reproducible sampling
`speed` != 1 is applied afterwards with a pitch-preserving time stretch (librosa).

Heavy dependencies (torch, transformers, parler_tts, piper) are imported lazily inside the
engine functions, so the English Kokoro pipeline never pulls in torch.
"""
from __future__ import annotations

import os
import threading

import numpy as np

from .config import resolve

_cache: dict[tuple, object] = {}
_lock = threading.Lock()


def synth(engine: str, text: str, voice_cfg: dict, speed: float) -> tuple[np.ndarray, int]:
    """Return (float32 mono samples, sample_rate) for one scene of narration."""
    engine = engine.lower()
    if engine == "kokoro":
        y, sr = _kokoro(text, voice_cfg, speed)
    elif engine == "parler":
        y, sr = _parler(text, voice_cfg, speed)
    elif engine == "piper":
        y, sr = _piper(text, voice_cfg, speed)
    elif engine in ("orpheus", "veena", "svara"):
        cfg = dict(voice_cfg)
        if engine != "orpheus":
            cfg.setdefault("prompt_style", engine)
        y, sr = _orpheus(text, cfg, speed)
    else:
        raise ValueError(
            f"unknown TTS engine: {engine!r} (expected kokoro, parler, piper, orpheus, veena or svara)"
        )
    return np.ascontiguousarray(y, dtype=np.float32).reshape(-1), int(sr)


# ---------------------------------------------------------------- helpers

def _cached(key: tuple, factory):
    with _lock:
        if key not in _cache:
            _cache[key] = factory()
        return _cache[key]


def trim_silence(y: np.ndarray, sr: int, top_db: float = 40.0, pad_s: float = 0.04) -> np.ndarray:
    """Cut leading/trailing silence (anything `top_db` below the peak), keeping a small pad."""
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    if y.size == 0:
        return y
    peak = float(np.max(np.abs(y)))
    if peak <= 0:
        return y
    # 10 ms RMS frames so isolated clicks don't count as speech
    hop = max(1, int(sr * 0.01))
    n = len(y) // hop
    if n == 0:
        return y
    rms = np.sqrt(np.mean(y[: n * hop].reshape(n, hop) ** 2, axis=1))
    loud = np.where(rms > peak * 10 ** (-top_db / 20))[0]
    if loud.size == 0:
        return y
    pad = int(sr * pad_s)
    start = max(0, loud[0] * hop - pad)
    end = min(len(y), (loud[-1] + 1) * hop + pad)
    return y[start:end]


def _time_stretch(y: np.ndarray, sr: int, speed: float) -> np.ndarray:
    """Pitch-preserving tempo change for engines without a native speed control."""
    if abs(speed - 1.0) < 0.01:
        return y
    try:
        import librosa
    except ImportError:  # optional: fall back to native speed
        return y
    return librosa.effects.time_stretch(y.astype(np.float32), rate=float(speed))


# ---------------------------------------------------------------- kokoro (onnx)

def _kokoro(text: str, cfg: dict, speed: float):
    from kokoro_onnx import Kokoro

    model, voices = str(resolve(cfg["model_path"])), str(resolve(cfg["voices_path"]))
    k = _cached(("kokoro", model, voices), lambda: Kokoro(model, voices))
    return k.create(text, voice=cfg["voice"], speed=speed, lang=cfg.get("lang", "en-us"))


# ---------------------------------------------------------------- parler (torch)

def _load_parler(name: str):
    import torch
    from parler_tts import ParlerTTSForConditionalGeneration
    from transformers import AutoTokenizer

    torch.set_num_threads(os.cpu_count() or 4)
    try:
        model = ParlerTTSForConditionalGeneration.from_pretrained(name, attn_implementation="sdpa")
    except (ValueError, TypeError):
        model = ParlerTTSForConditionalGeneration.from_pretrained(name)
    model = model.to("cpu").eval()
    tok = AutoTokenizer.from_pretrained(name)
    desc_tok = AutoTokenizer.from_pretrained(model.config.text_encoder._name_or_path)
    return model, tok, desc_tok


def _parler(text: str, cfg: dict, speed: float):
    import torch

    name = cfg.get("parler_model", "ai4bharat/indic-parler-tts")
    model, tok, desc_tok = _cached(("parler", name), lambda: _load_parler(name))
    desc = cfg.get("description") or (
        "Rohit speaks in a deep, slow, dramatic tone with very clear audio and no background noise."
    )
    if "seed" in cfg:
        torch.manual_seed(int(cfg["seed"]))
    d = desc_tok(desc, return_tensors="pt")
    p = tok(text, return_tensors="pt")
    with torch.inference_mode():
        audio = model.generate(
            input_ids=d.input_ids,
            attention_mask=d.attention_mask,
            prompt_input_ids=p.input_ids,
            prompt_attention_mask=p.attention_mask,
        )
    sr = int(model.config.sampling_rate)
    y = audio.to(torch.float32).cpu().numpy().reshape(-1)
    y = trim_silence(y, sr)
    return _time_stretch(y, sr, speed), sr


# ---------------------------------------------------------------- piper (onnx)

def _piper(text: str, cfg: dict, speed: float):
    from piper import PiperVoice, SynthesisConfig

    path = str(resolve(cfg["model_path"]))
    voice = _cached(("piper", path), lambda: PiperVoice.load(path))
    sc = SynthesisConfig(
        length_scale=float(cfg.get("length_scale", 1.0)) / max(speed, 0.1),
        noise_scale=float(cfg.get("noise_scale", 0.5)),
        noise_w_scale=float(cfg.get("noise_w", 0.333)),
    )
    chunks = list(voice.synthesize(text, syn_config=sc))
    if not chunks:
        return np.zeros(0, np.float32), voice.config.sample_rate
    y = np.concatenate([c.audio_float_array for c in chunks])
    return y, chunks[0].sample_rate


# ---------------------------------------------------------------- orpheus-style (llama.cpp + SNAC)

_START_OF_SPEECH, _END_OF_SPEECH = 128257, 128258
_START_OF_HUMAN, _END_OF_HUMAN = 128259, 128260
_START_OF_AI, _END_OF_AI = 128261, 128262
_BOS, _END_OF_TEXT, _END_OF_TURN, _AUDIO = 128000, 128001, 128009, 156939
_CODE_BASE = 128266  # first SNAC code token; 7 codebook slots of 4096 follow
_STOP = {_END_OF_SPEECH, _END_OF_AI, _END_OF_TURN, _END_OF_TEXT}
_ORPHEUS_DEFAULTS = {
    "veena": {"temperature": 0.4, "top_p": 0.9, "repetition_penalty": 1.05, "speaker": "agastya"},
    "svara": {"temperature": 0.75, "top_p": 0.9, "repetition_penalty": 1.1, "speaker": "Hindi (Male)"},
}


def _load_llama(cfg: dict):
    from llama_cpp import Llama

    if cfg.get("gguf_path"):
        path = str(resolve(cfg["gguf_path"]))
    else:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(cfg["gguf_repo"], cfg["gguf_file"])
    threads = int(cfg.get("n_threads") or os.cpu_count() or 4)
    return Llama(model_path=path, n_ctx=int(cfg.get("n_ctx", 4096)), n_threads=threads,
                 n_threads_batch=threads, n_batch=512, verbose=False)


def _load_snac(repo: str):
    import torch
    from snac import SNAC

    torch.set_num_threads(os.cpu_count() or 4)
    return SNAC.from_pretrained(repo).eval()


def _split_chunks(text: str, limit: int) -> list[str]:
    """Split at sentence ends (। ? ! .), then commas, so no chunk is much longer than `limit`."""
    import re

    text = " ".join(text.split())
    if len(text) <= limit:
        return [text] if text else []
    out: list[str] = []
    for sent in re.split(r"(?<=[।?!.])\s+", text):
        pieces = [sent] if len(sent) <= limit else re.split(r"(?<=[,;:—])\s+", sent)
        for p in pieces:
            if out and len(out[-1]) + 1 + len(p) <= limit:
                out[-1] += " " + p
            elif p:
                out.append(p)
    return out


def _orpheus_prompt(llm, style: str, speaker: str, text: str) -> list[int]:
    if style == "veena":
        ids = llm.tokenize(f"<spk_{speaker}> {text}".encode("utf-8"), add_bos=False, special=True)
        return [_START_OF_HUMAN, *ids, _END_OF_HUMAN, _START_OF_AI, _START_OF_SPEECH]
    if style == "svara":
        ids = llm.tokenize(f"{speaker}: {text}".encode("utf-8"), add_bos=False, special=False)
        return [_BOS, _START_OF_HUMAN, _AUDIO, *ids, _END_OF_HUMAN, _END_OF_TURN,
                _START_OF_AI, _START_OF_SPEECH]
    raise ValueError(f"unknown orpheus prompt_style {style!r} (expected veena or svara)")


def _snac_decode(snac, tokens: list[int]) -> np.ndarray:
    import torch

    codes = [t - _CODE_BASE for t in tokens if t >= _CODE_BASE]
    l0, l1, l2 = [], [], []
    for i in range(0, len(codes) - 6, 7):
        f = [codes[i + j] - j * 4096 for j in range(7)]
        if any(c < 0 or c > 4095 for c in f):
            continue  # malformed frame: skip instead of crashing the decoder
        l0.append(f[0])
        l1 += [f[1], f[4]]
        l2 += [f[2], f[3], f[5], f[6]]
    if not l0:
        return np.zeros(0, np.float32)
    with torch.inference_mode():
        audio = snac.decode([torch.tensor([lv], dtype=torch.int32) for lv in (l0, l1, l2)])
    return audio.squeeze().clamp(-1, 1).cpu().numpy().astype(np.float32)


def median_pitch(y: np.ndarray, sr: int) -> float:
    """Median speaking pitch in Hz (autocorrelation on voiced 40 ms frames); 0 if no voiced frames."""
    fr = int(sr * 0.04)
    hop, lo, hi, out = fr // 2, int(sr / 400), int(sr / 70), []
    for i in range(0, len(y) - fr, hop):
        x = y[i:i + fr] - y[i:i + fr].mean()
        if np.sqrt((x ** 2).mean()) < 0.02:
            continue
        c = np.correlate(x, x, "full")[fr - 1:]
        k = lo + int(np.argmax(c[lo:hi]))
        if c[k] > 0.3 * c[0]:
            out.append(sr / k)
    return float(np.median(out)) if out else 0.0


def _orpheus(text: str, cfg: dict, speed: float):
    style = cfg.get("prompt_style", "svara")
    d = {**_ORPHEUS_DEFAULTS[style], **cfg}
    model_key = cfg.get("gguf_path") or f"{cfg.get('gguf_repo')}/{cfg.get('gguf_file')}"
    llm = _cached(("llama", model_key), lambda: _load_llama(cfg))
    snac_repo = cfg.get("snac_repo", "hubertsiuzdak/snac_24khz")
    snac = _cached(("snac", snac_repo), lambda: _load_snac(snac_repo))
    sr = 24000
    gap = np.zeros(int(sr * float(d.get("chunk_gap", 0.12))), np.float32)
    parts: list[np.ndarray] = []
    for chunk in _split_chunks(text, int(d.get("chunk_chars", 180))):
        if style == "svara" and d.get("emotion"):
            chunk = f"{chunk} <{str(d['emotion']).strip('<>')}>"
        prompt = _orpheus_prompt(llm, style, d["speaker"], chunk)
        limit = int(d.get("max_tokens") or min(2400, int(len(chunk) * 1.3) * 7 + 100))
        # ONE narrator: the model sometimes drifts to a different speaker. Every line's pitch must sit in the
        # narrator's range (`pitch_range`, Hz); a line that doesn't is re-recorded with another seed.
        lo_hz, hi_hz = d.get("pitch_range") or (0, 10_000)
        best = None
        for attempt in range(int(d.get("pitch_retries", 4)) + 1):
            llm.set_seed(int(d.get("seed", 1234)) + 7919 * attempt)
            out: list[int] = []
            for tok in llm.generate(prompt, top_k=int(d.get("top_k", 50)), top_p=float(d["top_p"]),
                                    min_p=0.0, temp=float(d["temperature"]),
                                    repeat_penalty=float(d["repetition_penalty"]), reset=True):
                if tok in _STOP or len(out) >= limit:
                    break
                out.append(tok)
            y = trim_silence(_snac_decode(snac, out), sr)
            f0 = median_pitch(y, sr) if y.size else 0.0
            miss = 0.0 if lo_hz <= f0 <= hi_hz else min(abs(f0 - lo_hz), abs(f0 - hi_hz))
            if best is None or miss < best[0]:
                best = (miss, y)
            if miss == 0.0:
                break
            print(f"      (voice drifted to {f0:.0f} Hz, outside {lo_hz}-{hi_hz} Hz; re-recording the line)")
        if best[0] > 0 and d.get("pitch_strict"):
            # Never publish a line in the wrong voice: fail, so the whole video uses the (male) fallback voice
            raise RuntimeError(f"no take of a line matched the narrator's voice ({lo_hz}-{hi_hz} Hz)")
        y = best[1]
        if y.size:
            parts += [y, gap]
    if not parts:
        return np.zeros(0, np.float32), sr
    y = np.concatenate(parts[:-1])
    return _time_stretch(y, sr, speed), sr
