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
    v, vis = cfg["video"], cfg["visuals"]
    shots = [s.get("visual") or s.get("search") or script["title"] for s in script["scenes"]]
    cast = [c for c in script.get("cast") or [] if isinstance(c, dict) and c.get("name")]
    return ai_scene_clips(cfg, shots, durations, work, title=script["title"], cast=cast, width=v["width"],
                          height=v["height"], image_size=vis.get("image_size", [864, 1536]), log=log)


def cast_refs(cfg: dict, cast: list[dict], seed: int, work: Path, log=print) -> dict:
    """One portrait per main character, reused as an identity reference in every shot they appear in."""
    from . import imagegen
    vis = cfg["visuals"]
    if not (vis.get("character_refs") and cast):
        return {}
    try:
        refs = imagegen.character_sheet(cast, vis["style"].strip(), work, seed)
    except RuntimeError as e:  # references help consistency but are never worth losing the video for
        log(f"    [Images] character sheet skipped ({str(e)[:100]})")
        return {}
    log(f"    Character sheet: {', '.join(refs)}")
    return refs


def title_seed(title: str) -> int:
    import hashlib
    return int(hashlib.sha1(title.encode("utf-8")).hexdigest()[:7], 16)  # same seed = one look per video


def ai_scene_clips(cfg: dict, shots: list[str], durations: list[float], work: Path, *, title: str,
                   cast: list[dict], width: int, height: int, image_size, refs: dict | None = None,
                   max_images: int | None = None, seed: int | None = None, log=print) -> list[Path]:
    """Shots -> AI keyframes -> moving clips (camera move + embers + firelight) of each scene's duration.

    `max_images` caps the paid-for keyframes (the free daily image allowance): when there are more scenes, some
    consecutive scenes share a keyframe, each with its own camera move, so it never looks like a repeat.
    A keyframe that fails (e.g. the safety filter) reuses the previous one with a new move.
    """
    from . import imagegen, motion

    if not imagegen.enabled():
        raise RuntimeError("CF_ACCOUNT_ID / CF_API_TOKEN are not set; AI visuals need them")
    vis, v = cfg["visuals"], cfg["video"]
    style = vis["style"].strip()
    iw, ih = image_size
    seed = title_seed(title) if seed is None else seed
    refs = cast_refs(cfg, cast, seed, work, log) if refs is None else refs
    ember = (motion.embers(work / "embers.mp4", w=width // 2, h=height // 2, fps=v["fps"])
             if vis.get("embers", True) else None)
    n = len(shots)
    cap = max_images or n
    img_of = [min(cap - 1, i * cap // n) for i in range(n)] if n > cap else list(range(n))
    moves = motion.plan_moves(n, title)
    fade = float(v.get("crossfade", 0.4))
    clips, made = [], {}
    for i, (shot, dur) in enumerate(zip(shots, durations)):
        k = img_of[i]
        if k not in made:
            mine = [p for name, p in refs.items() if name.split()[0].lower() in shot.lower()]
            prompt = imagegen.scene_prompt(style, shot, cast, with_refs=bool(mine))
            try:
                made[k] = imagegen.generate(prompt, work / f"key_{k:03d}.jpg", iw, ih, seed + k, refs=mine)
            except RuntimeError as e:
                if not made:
                    raise
                log(f"    [Images] scene {i + 1} reuses the previous frame ({str(e)[:100]})")
                made[k] = made[max(made)]
        clips.append(motion.animate(made[k], work / f"scene_{i:03d}.mp4", dur + fade + 0.2, width, height,
                                    v["fps"], moves[i], ember, flicker=vis.get("flicker", True)))
        log(f"    [{i + 1}/{n}] {moves[i]}: {shot[:70]}")
    return clips
