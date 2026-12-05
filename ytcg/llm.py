"""OpenAI-compatible chat calls with model and provider fallback.

Groq free tier first; a provider marked `last_resort` (Cloudflare Workers AI: open models on the same free daily
allowance the images use) is only tried once the others are still rate-limited after waiting, so a cloud run
never stalls on a busy free tier; local Ollama last (offline / laptop runs).
"""
import json
import logging
import os
import re
import time

import requests

log = logging.getLogger(__name__)


class RateLimited(RuntimeError):
    """This model's quota is used up for a while; try the next model."""


def _call(provider: dict, model: str, system: str, user: str, temperature: float) -> str:
    headers = {}
    key_env = provider.get("api_key_env")
    if key_env:  # a name, or a list of names: the first one that is set wins (e.g. a per-channel key)
        names = [key_env] if isinstance(key_env, str) else list(key_env)
        key = next((k for k in (os.getenv(n, "").strip().strip('"') for n in names) if k), "")
        if not key:
            raise RuntimeError(f"{' / '.join(names)} is not set")
        headers["Authorization"] = f"Bearer {key}"
    body = {
        "model": model,
        "temperature": temperature,
        **({"response_format": {"type": "json_object"}} if provider.get("json_mode", True) else {}),
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    for attempt in range(4):
        base = os.path.expandvars(provider["base_url"])  # e.g. ${CF_ACCOUNT_ID} in the Cloudflare URL
        if provider["name"] == "ollama":  # inside Docker, Ollama is on the host
            base = os.getenv("OLLAMA_BASE_URL", base)
        resp = requests.post(base.rstrip("/") + "/chat/completions",
                             headers=headers, json=body, timeout=600)
        if resp.status_code == 429 and ("4006" in resp.text or "daily free allocation" in resp.text):
            raise RateLimited(f"{model} rate limited (retry in 86400s)")  # Cloudflare: allowance gone today
        if resp.status_code == 429:
            wait = float(resp.headers.get("retry-after", 0) or 0) or 10 * (attempt + 1)
            if wait > 60 or attempt == 3:  # daily quota gone: switch models rather than stall
                raise RateLimited(f"{model} rate limited (retry in {wait:.0f}s)")
            time.sleep(wait)  # per-minute limit: short pause
            continue
        if resp.status_code == 400 and "json_validate_failed" in resp.text and attempt < 3:
            # Strict JSON mode sometimes yields an empty generation; retry and parse JSON ourselves.
            body.pop("response_format", None)
            continue
        if not resp.ok:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:500]}")
        return resp.json()["choices"][0]["message"]["content"]
    raise RuntimeError(f"{model}: no valid reply after retries")


def _models(provider: dict, role: str | None) -> list[str]:
    chosen = provider.get("role_models", {}).get(role) if role else None
    if chosen is None:
        m = provider["model"]
        return [m] if isinstance(m, str) else list(m)
    return [chosen] if isinstance(chosen, str) else list(chosen)


def chat_json(cfg: dict, system: str, user: str, temperature: float | None = None,
              role: str | None = None) -> dict:
    """Ask each provider/model in order until one returns a JSON object.

    `role` picks the agent's model list from the provider's `role_models`. Free-tier limits are
    per model, so when one model's daily quota runs out the next one takes over.
    """
    llm = cfg["llm"]
    temp = llm.get("temperature", 0.8) if temperature is None else temperature
    main = [p for p in llm["providers"] if not p.get("last_resort")]
    backup = [p for p in llm["providers"] if p.get("last_resort")]
    for round_ in range(3):  # every model rate-limited: wait out the shortest limit (<= 10 min), try again
        errors, waits = [], []
        result = _try_all({**llm, "providers": main}, system, user, temp, role, errors, waits)
        if result is not None:
            return result
        if not waits or min(waits) > 600 or round_ == 2:
            if backup:  # still nothing: the paid-by-allowance backup keeps the Short on schedule
                result = _try_all({**llm, "providers": backup}, system, user, temp, None, errors, [])
                if result is not None:
                    return result
            break
        log.warning("All models rate limited; waiting %.0fs", min(waits) + 5)
        time.sleep(min(waits) + 5)
    raise RuntimeError("All LLM providers failed: " + " | ".join(errors))


def _try_all(llm, system, user, temp, role, errors, waits):
    for provider in llm["providers"]:
        for model in _models(provider, role):
            try:
                text = _call(provider, model, system, user, temp)
                text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
                match = re.search(r"\{.*\}", text, re.S)
                if not match:
                    raise ValueError(f"no JSON in reply: {text[:200]}")
                return json.loads(match.group(0))
            except Exception as e:  # fall through to the next model / provider
                errors.append(f"{provider['name']}/{model}: {e}")
                log.warning("LLM %s/%s failed: %s", provider["name"], model, e)
                if isinstance(e, RateLimited):
                    m = re.search(r"retry in (\d+)s", str(e))
                    waits.append(float(m.group(1)) if m else 60.0)
    return None
