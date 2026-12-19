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


def split_shots(durations: list[float], target: float = 2.4, max_per: int = 3) -> list[dict]:
    """Storytelling pace: each narration line is cut into 1-3 shots of about `target` seconds."""
    shots = []
    for i, d in enumerate(durations):
        k = max(1, min(max_per, round(d / target)))
        shots += [{"scene": i, "part": j, "parts": k, "seconds": d / k} for j in range(k)]
    return shots


def shot_fades(shots: list[dict], scene_fade: float, cut: float = 0.04) -> list[float]:
    """Fade after each shot: a quick dissolve between lines, a hard cut inside a line (last shot: 0)."""
    return [0.0 if i == len(shots) - 1 else (scene_fade if shots[i + 1]["scene"] != s["scene"] else cut)
            for i, s in enumerate(shots)]


# Bright, always-available footage: replaces a clip that would read as a black screen (deep-space starfields).
BRIGHT_FOOTAGE = ["earth from space", "sun surface", "colorful nebula", "aurora borealis", "earth clouds orbit",
                  "rocket launch", "moon surface", "planet earth"]


def stock_shots(cfg: dict, script: dict, shots: list[dict], work: Path, used: set[str]) -> list[Path]:
    """Real footage for every shot: each cut inside a line gets a different clip of the same subject."""
    v, vis = cfg["video"], cfg.get("visuals") or {}
    moods = vis.get("fallback_queries")  # story channels: mood footage only (the scene text won't match stock)
    if moods:
        cfg = {**cfg, "visuals": {**vis, "generic_footage": moods}}
    clips = []
    for i, s in enumerate(shots):
        query = moods[i % len(moods)] if moods else script["scenes"][s["scene"]].get("search") or script["title"]
        title = moods[(i + 3) % len(moods)] if moods else script.get("visual_title", script["title"])
        clips.append(_lit_clip(cfg, work, i, used, s["seconds"] + 0.5, query, title))
    return clips


def _lit_clip(cfg: dict, work: Path, idx: int, used: set[str], seconds: float, query: str, title: str,
              tries: int = 4) -> Path:
    """A clip for one shot that will NOT read as black screen in the final QC: up to `tries` matches for the
    scene, then bright fallback footage (each verified the same way the QC checks the finished video)."""
    v, vis = cfg["video"], cfg.get("visuals") or {}
    clip = None
    for _ in range(tries):  # a nearly black clip is a swipe: skip it (its id stays used) and take the next one
        try:
            clip = pick_visual(query, work, idx, used, seconds, v["width"], v["height"], title=title, cfg=cfg)
        except RuntimeError:
            break
        if is_lit(clip, seconds, vis):
            return clip
    bright = list(vis.get("bright_footage") or vis.get("fallback_queries") or BRIGHT_FOOTAGE)
    random.shuffle(bright)
    bcfg = {**cfg, "visuals": {**vis, "generic_footage": bright}}
    for q in bright:
        try:
            alt = pick_visual(q, work, idx, used, seconds, v["width"], v["height"], title=q, cfg=bcfg)
        except RuntimeError:
            continue
        clip = alt
        if is_lit(clip, seconds, vis):
            return clip
    if clip is None:
        raise RuntimeError(f"No stock video found for scene '{query}'")
    return clip


def is_lit(clip: Path, seconds: float, vis: dict | None = None) -> bool:
    """True when the part of the clip we use is bright enough and has no black-screen stretch."""
    vis = vis or {}
    return (_brightness(clip) >= float(vis.get("min_brightness", 22))
            and black_share(clip, seconds) <= float(vis.get("max_black_share", 0.1)))


def black_share(clip: Path, seconds: float) -> float:
    """Share (0-1) of the first `seconds` that the QC's black detector would flag as black picture."""
    import re
    import subprocess

    from .render import FFMPEG
    proc = subprocess.run([FFMPEG, "-hide_banner", "-t", f"{max(seconds, 0.5):.2f}", "-i", str(clip), "-an", "-vf",
                           "scale=270:-2,blackdetect=d=0.4:pic_th=0.97", "-f", "null", "-"],
                          capture_output=True, text=True, errors="replace")
    black = sum(float(x) for x in re.findall(r"black_duration:([\d.]+)", proc.stderr))
    return black / max(seconds, 0.5)


def relight_shots(cfg: dict, clips: list[Path], shots: list[dict], work: Path, used: set[str], log=print) -> int:
    """Repair pass after a black-picture QC failure: every dark shot gets bright footage. Returns shots replaced."""
    vis = cfg.get("visuals") or {}
    fixed = 0
    for i, (clip, s) in enumerate(zip(clips, shots)):
        sec = s["seconds"] + 0.5
        if is_lit(clip, sec, vis):
            continue
        bright = list(vis.get("bright_footage") or vis.get("fallback_queries") or BRIGHT_FOOTAGE)
        q = bright[i % len(bright)]
        clips[i] = _lit_clip(cfg, work, i, used, sec, q, q, tries=1)
        fixed += 1
    log(f"    [QC] replaced {fixed} dark shot(s) with brighter footage")
    return fixed


def _brightness(clip: Path) -> float:
    """Average luma (0-255) over the first seconds of a clip; 255 if it can't be measured."""
    import re
    import subprocess

    from .render import FFMPEG
    proc = subprocess.run([FFMPEG, "-hide_banner", "-t", "3", "-i", str(clip), "-vf",
                           "scale=270:-2,signalstats,metadata=print:key=lavfi.signalstats.YAVG", "-f", "null", "-"],
                          capture_output=True, text=True, errors="replace")
    vals = [float(x) for x in re.findall(r"YAVG=([\d.]+)", proc.stderr)]
    return sum(vals) / len(vals) if vals else 255.0


def ai_clips(cfg: dict, script: dict, durations: list[float], work: Path, log=print,
             story_shots: list[dict] | None = None) -> list[Path]:
    """Story channels with `visuals.source: ai`: one AI keyframe per scene, brought to life by motion.py.
    With `story_shots` (split_shots) every shot gets its own clip: wide, close-up and detail cut from the keyframe."""
    v, vis = cfg["video"], cfg["visuals"]
    shots = [s.get("visual") or s.get("search") or script["title"] for s in script["scenes"]]
    motions = [s.get("motion", "") for s in script["scenes"]]
    cast = [c for c in script.get("cast") or [] if isinstance(c, dict) and c.get("name")]
    return ai_scene_clips(cfg, shots, durations, work, title=script["title"], cast=cast, width=v["width"],
                          height=v["height"], image_size=vis.get("image_size", [864, 1536]), motions=motions,
                          story_shots=story_shots, log=log)


def cast_refs(cfg: dict, cast: list[dict], seed: int, work: Path, log=print) -> dict:
    """One portrait per main character, reused as an identity reference in every shot they appear in."""
    from . import imagegen
    vis = cfg["visuals"]
    if not (vis.get("character_refs") and cast):
        return {}
    try:
        refs = imagegen.character_sheet(cast, vis["style"].strip(), work, seed)
    except imagegen.QuotaExhausted:
        raise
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
                   max_images: int | None = None, seed: int | None = None, motions: list[str] | None = None,
                   real_video: bool = True, story_shots: list[dict] | None = None, log=print) -> list[Path]:
    """Shots -> AI keyframes -> moving clips of each scene's duration.

    With `video_ai` on (ytcg/videogen.py), every keyframe becomes REAL video: an open video model animates the
    characters, cloth, fire and camera on Kaggle's free GPU, guided by the scene's "motion" line. Without it (or
    for the few scenes the GPU job misses) motion.py moves a camera over the still with embers and firelight.

    `max_images` caps the keyframes (the free daily image allowance): when there are more scenes, some
    consecutive scenes share a keyframe, each with its own motion, so it never looks like a repeat.
    A keyframe that fails (e.g. the safety filter) reuses the previous one.
    """
    from . import imagegen, motion, videogen

    if not imagegen.enabled():
        raise RuntimeError("CF_ACCOUNT_ID / CF_API_TOKEN are not set; AI visuals need them")
    vis, v = cfg["visuals"], cfg["video"]
    style = vis["style"].strip()
    iw, ih = image_size
    seed = title_seed(title) if seed is None else seed
    refs = cast_refs(cfg, cast, seed, work, log) if refs is None else refs
    n = len(shots)
    motions = (motions or []) + [""] * n
    cap = max_images or n
    img_of = [min(cap - 1, i * cap // n) for i in range(n)] if n > cap else list(range(n))
    fade = float(v.get("crossfade", 0.4))
    made = {}
    for i, shot in enumerate(shots):
        k = img_of[i]
        if k in made:
            continue
        mine = [p for name, p in refs.items() if name.split()[0].lower() in shot.lower()]
        prompt = imagegen.scene_prompt(style, shot, cast, with_refs=bool(mine))
        try:
            made[k] = imagegen.generate(prompt, work / f"key_{k:03d}.jpg", iw, ih, seed + k, refs=mine)
        except RuntimeError as e:
            if not made or (isinstance(e, imagegen.QuotaExhausted) and len(made) < len(set(img_of)) / 2):
                raise
            log(f"    [Images] scene {i + 1} reuses the previous frame ({str(e)[:100]})")
            made[k] = made[max(made)]
    log(f"    {len(made)} keyframe(s) drawn")

    videos: dict[str, Path] = {}
    if real_video and videogen.enabled(cfg):
        va = cfg["video_ai"]
        gw, gh = va.get("size_portrait", [576, 1024]) if height > width else va.get("size_landscape", [1024, 576])
        tail = va.get("prompt_style", "").strip()
        items = [{"id": f"s{i:03d}", "image": made[img_of[i]], "seconds": durations[i] + fade + 0.2,
                  "prompt": ". ".join(x.strip().rstrip(".") for x in (motions[i], shots[i], tail) if x.strip()),
                  "w": gw, "h": gh, "seed": seed + i} for i in range(n)]
        try:
            videos = videogen.animate_scenes(cfg, items, work, log)
        except RuntimeError as e:
            log(f"    [Video] GPU job failed: {str(e)[:300]}")
        if len(videos) < n:  # never miss a publish slot: missing scenes fall back to a camera move
            log(f"    [Video] WARNING: {n - len(videos)}/{n} scene(s) without AI video; using the camera-move backup")

    depth_on = vis.get("depth", True)
    ember = None
    if vis.get("embers", True):
        ember = motion.embers(work / "embers.mp4", w=width // 2, h=height // 2, fps=v["fps"])
    flicker = vis.get("flicker", True)

    if story_shots:  # Shorts: 1-3 shots per line, each its own framing and 2.5D move
        plan = motion.plan_depth_moves if depth_on else motion.plan_moves
        moves = plan(len(story_shots), title)
        fades = shot_fades(story_shots, float(cfg.get("story", {}).get("scene_fade", fade)))
        framings = ["wide", "close", "detail"]
        clips = []
        for j, s in enumerate(story_shots):
            i = s["scene"]
            vid = videos.get(f"s{i:03d}") if s["part"] == 0 else None
            if vid:
                clips.append(vid)
                continue
            framing = motion.FRAMINGS[framings[s["part"] % 3]]
            clips.append(motion.animate(made[img_of[i]], work / f"shot_{j:03d}.mp4", s["seconds"] + fades[j] + 0.2,
                                        width, height, v["fps"], moves[j], ember, flicker=flicker, framing=framing))
            log(f"    [{j + 1}/{len(story_shots)}] {framings[s['part'] % 3]} {moves[j]}: {shots[i][:60]}")
        return clips

    moves = motion.plan_depth_moves(n, title) if depth_on else motion.plan_moves(n, title)
    clips = []
    for i, (shot, dur) in enumerate(zip(shots, durations)):
        vid = videos.get(f"s{i:03d}")
        if vid:
            clips.append(vid)
            log(f"    [{i + 1}/{n}] video: {(motions[i] or shot)[:70]}")
            continue
        clips.append(motion.animate(made[img_of[i]], work / f"scene_{i:03d}.mp4", dur + fade + 0.2, width, height,
                                    v["fps"], moves[i], ember, flicker=flicker))
        log(f"    [{i + 1}/{n}] {moves[i]}: {shot[:70]}")
    return clips
