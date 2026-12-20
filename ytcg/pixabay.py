"""Pixabay stock videos (free key; Pixabay Content License allows commercial use)."""
import os
import random
import re
import time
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


def _relevant(hit: dict, words: list[str], need: int) -> bool:
    """Pixabay matches loosely; keep only hits whose tags mention `need` key words of the query."""
    tags = set(re.findall(r"[a-z]+", hit.get("tags", "").lower()))
    matched = sum(1 for w in words[:3] if w in tags or w.rstrip("s") in tags)
    return matched >= min(need, len(words[:3]))


# Every clip must carry a real space tag, so "survey data" can't return a finance chart and
# "numerous" can't return koi fish. Earth-nature footage counts only when the scene asks for it.
SPACE_TAGS = {"space", "galaxy", "galaxies", "star", "stars", "planet", "planets", "universe", "nebula", "cosmos",
              "astronomy", "earth", "moon", "sun", "solar", "orbit", "satellite", "astronaut", "rocket", "milky",
              "comet", "asteroid", "meteor", "meteorite", "eclipse", "aurora", "telescope", "cosmic", "mars",
              "jupiter", "saturn", "spacecraft", "spaceship", "supernova", "starry", "astronomical", "celestial"}
NATURE_TAGS = {"ocean", "sea", "waves", "volcano", "lava", "storm", "lightning", "clouds", "ice", "desert",
               "earthquake", "tsunami", "tide", "tides", "glacier", "sunset", "sunrise", "night", "sky"}


# Earthly subjects that make a "space" clip off-topic (a castle under the stars is not a rogue planet).
OFF_TOPIC_TAGS = {"building", "church", "castle", "house", "city", "pier", "bridge", "people", "person", "man",
                  "woman", "girl", "boy", "tree", "forest", "flower", "car", "road", "street", "office", "business",
                  "finance", "graph", "chart", "review", "fish", "animal", "dog", "cat", "food", "tent", "camping",
                  "christmas", "ornament", "decoration", "bauble", "holiday", "gift", "bokeh", "snowflake", "toy"}


# Cheap-looking motion graphics and cartoons: watchable channels use real or photoreal footage.
CHEESY_TAGS = {"cartoon", "illustration", "drawing", "comic", "clipart", "abstract", "pattern", "lines", "tunnel",
               "particles", "particle", "loop", "wallpaper", "glitter", "fantasy", "digital", "geometric", "neon",
               "hyperspace", "warp", "kaleidoscope", "fractal", "intro", "logo", "text", "title"}


def _stem(word: str) -> str:
    word = {"starry": "star", "galaxies": "galaxy", "meteorite": "meteor", "spaceship": "spacecraft"}.get(word, word)
    return word[:-1] if word.endswith("s") and len(word) > 3 else word


# The original channel's theme. Other channels pass their own (`visuals:` in their config).
SPACE_THEME = {"tags": SPACE_TAGS, "nature": NATURE_TAGS, "off": OFF_TOPIC_TAGS, "min": 2}


def theme_from_cfg(vis: dict | None) -> dict:
    if not vis or not vis.get("theme_tags"):
        return SPACE_THEME
    return {"tags": set(vis["theme_tags"]), "nature": set(vis.get("scene_tags", [])),
            "off": set(vis.get("off_topic_tags", [])), "min": int(vis.get("min_theme_tags", 1))}


def _space_strength(hit: dict, theme: dict = SPACE_THEME) -> int:
    """How many distinct on-theme concepts a clip is tagged with (star/stars/starry count once)."""
    tags = {_stem(t) for t in re.findall(r"[a-z]+", hit.get("tags", "").lower())}
    penalty = 2 * len({_stem(t) for t in theme["off"]} & tags) + len({_stem(t) for t in CHEESY_TAGS} & tags)
    return len({_stem(t) for t in theme["tags"]} & tags) - penalty


def _on_theme(hit: dict, words: list[str], theme: dict = SPACE_THEME) -> bool:
    """Real space footage carries 2+ distinct space tags (a fishpond or "five star reviews" has at most one);
    Earth-nature footage passes when it shows what the scene asked for (e.g. "ocean waves")."""
    tags = {_stem(t) for t in re.findall(r"[a-z]+", hit.get("tags", "").lower())}
    asked = {_stem(w) for w in words}
    return _space_strength(hit, theme) >= theme["min"] or bool({_stem(t) for t in theme["nature"]} & asked & tags)


def _best_file(hit: dict) -> dict | None:
    """Highest-resolution rendition of a video hit (Pixabay's "large" is 4K when the source is)."""
    files = [f for f in hit["videos"].values() if f.get("url")]
    return max(files, key=lambda f: f.get("width", 0) * f.get("height", 0), default=None)


def _score(hit: dict, ratio: float = 9 / 16, theme: dict = SPACE_THEME) -> tuple:
    """Rank clips: clearly-space footage, then sharp on the target frame (`ratio` = width/height),
    then real camera footage over animation, then pixel count and popularity."""
    f = _best_file(hit) or {}
    w, h = f.get("width", 0), f.get("height", 0)
    # Pixels left after center-cropping to the target frame - what actually ends up on screen.
    vis_w, vis_h = min(w, h * ratio), min(h, w / ratio)
    real = 1 if hit.get("type") == "film" else 0
    return (min(_space_strength(hit, theme), 3), min(vis_w, vis_h) >= 1080, real, vis_w * vis_h, hit.get("likes", 0))


_SEARCH_CACHE: dict[str, list[dict]] = {}


def _search(q: str) -> list[dict]:
    """Pixabay video search, cached for the run (the fallback chains repeat the same queries many times;
    Pixabay also asks clients to cache). A 429 (100 requests/min limit) or 5xx waits and retries instead of
    looking like 'no footage found', which used to fail whole Shorts."""
    if q in _SEARCH_CACHE:
        return _SEARCH_CACHE[q]
    for attempt in range(4):
        r = requests.get(API + "videos/", timeout=30, params={
            "key": _key(), "q": q, "safesearch": "true", "per_page": 100, "order": "popular",
        })
        if r.status_code == 429 or r.status_code >= 500:
            wait = int(r.headers.get("X-RateLimit-Reset", 0) or 0) + 2
            time.sleep(min(max(wait, 10 * (attempt + 1)), 65))
            continue
        r.raise_for_status()
        _SEARCH_CACHE[q] = r.json().get("hits", [])
        return _SEARCH_CACHE[q]
    r.raise_for_status()
    return []


def fetch_video(query: str, dest: Path, used: set[str], min_seconds: float,
                need: int = 2, min_width: int = 1920, ratio: float = 9 / 16,
                theme: dict = SPACE_THEME) -> Path | None:
    """Download the sharpest relevant Pixabay clip for `query` that is at least `min_seconds` long.

    `need` = how many key words of the query must appear in the clip's tags.
    """
    words = _keywords(query)
    if not words:
        return None
    # Pixabay search works best with 1-3 words; long phrases return loose matches.
    hits = [h for h in _search(" ".join(words[:3])[:100])
            if f"pixabay-v{h['id']}" not in used and h.get("duration", 0) >= min_seconds
            and _relevant(h, words, need) and _on_theme(h, words, theme)
            and (_best_file(h) or {}).get("width", 0) >= min_width]
    hits.sort(key=lambda h: _score(h, ratio, theme), reverse=True)
    for h in hits[:5]:
        choice = _best_file(h)
        try:
            data = requests.get(choice["url"], timeout=300)
            data.raise_for_status()
        except requests.RequestException:
            continue
        dest.write_bytes(data.content)
        used.add(f"pixabay-v{h['id']}")
        return dest
    return None
