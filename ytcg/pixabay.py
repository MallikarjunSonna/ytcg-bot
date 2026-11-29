"""Pixabay stock videos/photos (free key; Pixabay Content License allows commercial use)."""
import os
import random
import re
from pathlib import Path

import requests

API = "https://pixabay.com/api/"


def _key() -> str:
    return os.getenv("PIXABAY_API_KEY", "").strip().strip('"')


def enabled() -> bool:
    return bool(_key())


_STOP = {"the", "a", "an", "of", "in", "on", "from", "to", "and", "with", "view", "close", "up", "shot",
         "animation", "simulation", "visualization", "footage", "video", "macro", "cross", "section", "distant"}


def _keywords(query: str) -> list[str]:
    return [w for w in re.findall(r"[a-z]+", query.lower()) if w not in _STOP and len(w) > 2]


def _relevant(hit: dict, words: list[str]) -> bool:
    """Pixabay matches loosely; keep only hits whose tags mention a key word of the query."""
    tags = set(re.findall(r"[a-z]+", hit.get("tags", "").lower()))
    matched = sum(1 for w in words[:3] if w in tags or w.rstrip("s") in tags)
    return matched >= min(2, len(words[:3]))


def fetch_video(query: str, dest: Path, used: set[str], min_seconds: float) -> Path | None:
    """Download a relevant Pixabay video clip for `query` that is at least `min_seconds` long."""
    words = _keywords(query)
    if not words:
        return None
    # Pixabay search works best with 1-3 words; long phrases return loose matches.
    r = requests.get(API + "videos/", timeout=30, params={
        "key": _key(), "q": " ".join(words[:3])[:100], "safesearch": "true", "per_page": 50,
    })
    r.raise_for_status()
    hits = [h for h in r.json().get("hits", [])
            if f"pixabay-v{h['id']}" not in used and h.get("duration", 0) >= min_seconds
            and _relevant(h, words)]
    # Portrait clips fit Shorts best; otherwise any clip (it gets cropped to vertical).
    hits.sort(key=lambda h: h["videos"]["medium"]["height"] < h["videos"]["medium"]["width"])
    for h in hits[:5]:
        v = h["videos"]
        choice = v.get("large") if v.get("large", {}).get("url") else v["medium"]
        if not choice.get("url"):
            continue
        try:
            data = requests.get(choice["url"], timeout=120)
            data.raise_for_status()
        except requests.RequestException:
            continue
        dest.write_bytes(data.content)
        used.add(f"pixabay-v{h['id']}")
        return dest
    return None


def fetch_photo(query: str, dest: Path, used: set[str]) -> Path | None:
    words = _keywords(query)
    if not words:
        return None
    r = requests.get(API, timeout=30, params={
        "key": _key(), "q": " ".join(words[:3])[:100], "image_type": "photo", "safesearch": "true",
        "per_page": 30,
    })
    r.raise_for_status()
    hits = [h for h in r.json().get("hits", [])
            if f"pixabay-p{h['id']}" not in used and _relevant(h, words)]
    random.shuffle(hits)
    for h in hits[:5]:
        try:
            data = requests.get(h["largeImageURL"], timeout=60)
            data.raise_for_status()
        except requests.RequestException:
            continue
        dest.write_bytes(data.content)
        used.add(f"pixabay-p{h['id']}")
        return dest
    return None
