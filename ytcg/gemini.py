"""Google Gemini (free tier): story writing, looking at footage, and the narrator's voice."""
import base64
import io
import json
import logging
import os
import re
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import numpy as np
import requests
import soundfile as sf

log = logging.getLogger(__name__)
BASE = "https://generativelanguage.googleapis.com/v1beta/"
# Free-tier models get busy or slow at different times, so each job has several to try.
THINKERS = ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-4-hydrogen", "gemini-3.8-flash",
            "gemini-3.1-flash-lite", "gemini-3.5-flash-lite"]
LOOKERS = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.6-flash", "gemini-3.7-flash"]
PAUSES = [15, 45, 90, 180, 300, 420]  # "high demand" passes: wait it out (17 min in all) before giving up
VOICES = ["gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts"]  # the same named voice exists in both

_busy: dict[str, float] = {}  # model -> when it last failed or was too slow


def _key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip().strip('"')
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not set")
    return key


def _post(path: str, body: dict, timeout: int) -> dict:
    r = requests.post(BASE + path, headers={"x-goog-api-key": _key()}, json=body, timeout=timeout)
    if not r.ok:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
    return r.json()


def _groq(prompt: str, images: list[bytes], temperature: float) -> dict:
    """Backup on separate free capacity: an open model that can also look at pictures."""
    key = next(k for k in (os.environ.get(n, "").strip().strip('"') for n in ("GROQ_API_KEY_MYTH", "GROQ_API_KEY")) if k)
    content = [{"type": "text", "text": prompt + "\nReply with the JSON only."}]
    content += [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(i).decode()}}
                for i in images]
    r = requests.post("https://api.groq.com/openai/v1/chat/completions", headers={"Authorization": f"Bearer {key}"},
                      timeout=90, json={"model": "qwen/qwen3.8-27b", "temperature": temperature,
                                        "messages": [{"role": "user", "content": content}]})
    if not r.ok:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
    text = re.sub(r"<think>.*?</think>", "", r.json()["choices"][0]["message"]["content"], flags=re.S)
    return json.loads(re.findall(r"```json\s*(\{.*?\})\s*```", text, re.S)[-1] if "```json" in text
                      else re.search(r"\{.*\}", text, re.S).group(0))


def ask_json(prompt: str, images: list[bytes] = (), models: list[str] | None = None, temperature: float = 0.8,
             timeout: int = 80, creative: bool = False) -> dict:
    """One JSON answer. Several Gemini models race; when all are busy the backup answers, except for `creative`
    work (the story itself), which waits for Gemini: its Hindi is far better."""
    parts = [{"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(i).decode()}} for i in images]
    body = {"contents": [{"parts": [*parts, {"text": prompt}]}],
            "generationConfig": {"temperature": temperature, "responseMimeType": "application/json",
                                 "thinkingConfig": {"thinkingLevel": "low"}}}
    names = list(models or (LOOKERS if images else THINKERS))
    names.sort(key=lambda m: _busy.get(m, 0) > time.time() - 600)  # models that just failed go to the back
    errors = []

    def one(model: str) -> dict:
        reply = _post(f"models/{model}:generateContent", body, timeout)
        text = "".join(p.get("text", "") for p in reply["candidates"][0]["content"]["parts"] if not p.get("thought"))
        return json.loads(re.search(r"\{.*\}", text, re.S).group(0))

    for round_ in range(len(PAUSES)):
        pool = ThreadPoolExecutor(len(names))
        waiting, queue = {}, list(names)
        try:
            while queue or waiting:
                if queue:
                    m = queue.pop(0)
                    waiting[pool.submit(one, m)] = m
                # give the newest model a head start; if it is slow the next one starts too and the first answer wins
                done, _ = wait(waiting, timeout=20 if queue else None, return_when=FIRST_COMPLETED)
                for f in done:
                    m = waiting.pop(f)
                    try:
                        return f.result()
                    except Exception as e:
                        _busy[m] = time.time()
                        errors.append(f"{m}: {str(e)[:120]}")
                        log.warning("Gemini %s", errors[-1])
        finally:
            for m in waiting.values():  # still thinking when another one answered
                _busy[m] = time.time()
            pool.shutdown(wait=False, cancel_futures=True)
        if not creative:
            try:
                return _groq(prompt, list(images), temperature)
            except Exception as e:
                errors.append(f"groq: {str(e)[:120]}")
                log.warning("Backup %s", errors[-1])
        time.sleep(PAUSES[round_])
    raise RuntimeError("Gemini gave no answer: " + " | ".join(errors[-4:]))


def speak(text: str, voice: str, style: str) -> tuple[np.ndarray, int]:
    """The whole script in one take (an even voice from start to end)."""
    body = {"input": [{"type": "user_input", "content": [{"type": "text", "text": text, "annotations": [
                {"type": "speech_metadata", "style": style}]}]}],
            "response_format": {"type": "audio"}, "generation_config": {"speech_config": [{"voice": voice}]}}
    errors = []
    for round_ in range(len(PAUSES)):
        # the full model sounds the most human: the lighter one only steps in when it stays unavailable
        for model in VOICES[:1] if round_ < 3 else VOICES:
            try:
                reply = _post("interactions", {"model": model, **body}, 150)
                audio = [c for s in reply["steps"] if s.get("type") == "model_output" for c in s["content"]
                         if c.get("type") == "audio"][-1]
                raw = base64.b64decode(audio["data"])
                if raw[:4] == b"RIFF":
                    samples, sr = sf.read(io.BytesIO(raw), dtype="float32")
                else:
                    samples, sr = np.frombuffer(raw, "<i2").astype("float32") / 32768, 24000
                return samples, sr
            except Exception as e:
                errors.append(f"{model}: {str(e)[:160]}")
        time.sleep(PAUSES[round_])
    raise RuntimeError("Gemini voice failed: " + " | ".join(errors))
