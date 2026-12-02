"""Scene visuals: full-screen stock video clips from Pixabay (free; Pixabay Content License)."""
import random
from pathlib import Path

import requests

# Cinematic, always-available footage used when nothing matches the scene itself.
GENERIC_FOOTAGE = ["galaxy", "nebula", "stars space", "earth space", "milky way", "planet space", "universe"]


def pick_visual(query: str, work: Path, idx: int, used: set[str], seconds: float,
                width: int, height: int, title: str = "", cfg: dict | None = None) -> Path:
    """Full-screen stock VIDEO for a scene (no still photos), from most to least specific search:
    scene words (2 must match) -> best scene word -> title words -> generic cinematic space footage.
    """
    from . import pixabay

    if not pixabay.enabled():
        raise RuntimeError("PIXABAY_API_KEY is not set; video-only visuals need it")
    dest = work / f"scene_{idx:02d}.mp4"
    vis = (cfg or {}).get("visuals") or {}
    theme = pixabay.theme_from_cfg(vis)
    generic = vis.get("generic_footage") or GENERIC_FOOTAGE
    words = pixabay._keywords(query)
    attempts = [(query, 2), *[(w, 1) for w in words[:2]], (title, 2),
                *[(g, 1) for g in random.sample(generic, len(generic))]]
    for q, need in attempts:
        if not q:
            continue
        try:
            clip = pixabay.fetch_video(q, dest, used, seconds, need=need, ratio=width / height, theme=theme)
        except requests.RequestException:
            continue
        if clip:
            return clip
    raise RuntimeError(f"No stock video found for scene '{query}'")
