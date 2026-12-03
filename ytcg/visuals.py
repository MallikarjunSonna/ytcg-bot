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


def ai_clips(cfg: dict, script: dict, durations: list[float], work: Path, log=print) -> list[Path]:
    """Story channels with `visuals.source: ai`: one AI keyframe per scene, brought to life by motion.py."""
    import hashlib

    from . import imagegen, motion

    if not imagegen.enabled():
        raise RuntimeError("CF_ACCOUNT_ID / CF_API_TOKEN are not set; AI visuals need them")
    vis, v = cfg["visuals"], cfg["video"]
    style = vis["style"].strip()
    iw, ih = vis.get("image_size", [864, 1536])
    seed = int(hashlib.sha1(script["title"].encode("utf-8")).hexdigest()[:7], 16)  # same seed = one look per video
    cast = [c for c in script.get("cast") or [] if isinstance(c, dict) and c.get("name")]
    refs = imagegen.character_sheet(cast, style, work, seed) if vis.get("character_refs") and cast else {}
    if refs:
        log(f"    Character sheet: {', '.join(refs)}")
    ember = motion.embers(work / "embers.mp4", fps=v["fps"]) if vis.get("embers", True) else None
    moves = motion.plan_moves(len(script["scenes"]), script["title"])
    fade = float(v.get("crossfade", 0.4))
    clips = []
    for i, (scene, dur) in enumerate(zip(script["scenes"], durations)):
        shot = scene.get("visual") or scene.get("search") or script["title"]
        mine = [p for name, p in refs.items() if name.split()[0].lower() in shot.lower()]
        prompt = imagegen.scene_prompt(style, shot, cast, with_refs=bool(mine))
        try:
            img = imagegen.generate(prompt, work / f"key_{i:02d}.jpg", iw, ih, seed + i, refs=mine)
        except RuntimeError as e:
            if not clips:
                raise
            log(f"    [Images] scene {i + 1} kept the previous frame ({str(e)[:100]})")
            img = work / f"key_{i - 1:02d}.jpg"  # a new camera move on the last frame beats losing the video
        clips.append(motion.animate(img, work / f"scene_{i:02d}.mp4", dur + fade + 0.2, v["width"], v["height"],
                                    v["fps"], moves[i], ember, flicker=vis.get("flicker", True)))
        log(f"    [{i + 1}/{len(script['scenes'])}] {moves[i]}: {shot[:70]}")
    return clips
