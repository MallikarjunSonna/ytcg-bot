"""Deepgram Flux TTS: human-like narration through the REST API (voice.engine: deepgram, voice.voice: flux-...)."""
import io
import os
import time

import requests
import soundfile as sf

URL = "https://api.deepgram.com/v2/speak"


def synth(text: str, model: str, tries: int = 3):
    """One narration line -> (float32 samples, sample rate). Raises when the key, credit or service is missing."""
    key = os.environ.get("DEEPGRAM_API_KEY", "").strip()
    if not key:
        raise RuntimeError("DEEPGRAM_API_KEY is not set")
    params = {"model": model, "encoding": "linear16", "container": "wav", "sample_rate": 48000, "mip_opt_out": "true"}
    error = ""
    for attempt in range(tries):
        try:
            r = requests.post(URL, params=params, headers={"Authorization": f"Token {key}"}, json={"text": text},
                              timeout=60)
        except requests.RequestException as e:
            error = type(e).__name__
        else:
            if r.ok:
                return sf.read(io.BytesIO(r.content), dtype="float32")
            error = f"HTTP {r.status_code} {r.text[:200]}"
            if r.status_code < 500 and r.status_code != 429:
                break  # wrong key, no credit left, unknown voice: retrying won't help
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Deepgram voice failed: {error}")
