"""One end-to-end run: script -> voice -> visuals -> captions -> video -> upload."""
import json
import re
import shutil
from datetime import datetime, timedelta
from pathlib import Path

from .captions import write_ass
from .config import resolve
from .render import render
from .store import load_history as _load_history, save_history as _save_history
from .agents import write_script
from .visuals import pick_visual, relight_shots, shot_fades, split_shots, stock_shots
from .voice import narrate


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:50] or "short"


def pending_part2(history: list[dict]) -> dict | None:
    """The newest part 1 (made in the last 4 days) whose part 2 doesn't exist yet, with its video id."""
    shorts = [h for h in history if h.get("kind", "short") == "short" and h.get("script")]
    done = {(h["script"].get("series") or {}).get("part1_title") for h in shorts}
    for h in reversed(shorts):
        ser = h["script"].get("series") or {}
        if ser.get("part") == 1 and h["title"] not in done:
            if datetime.fromisoformat(h["created"]) < datetime.now() - timedelta(days=4):
                return None  # too old: viewers have moved on, start fresh stories
            return {**h["script"], "title": h["title"], "video_id": h.get("video_id")}
    return None


def make_short(cfg: dict, log=print, script: dict | None = None) -> dict:
    """Make one Short. `script` skips writing (used for the best Critic-rejected script as a last resort)."""
    if (cfg.get("script") or {}).get("engine") == "truestory":  # India channel: its own writers' room and editor
        from .truestory import make_story
        return make_story(cfg, log)
    history = _load_history(cfg)
    v = cfg["video"]

    if script is None:
        log("1/5 Agents writing script...")
        shorts = [h for h in history if h.get("kind", "short") == "short"]
        recent = [(h.get("script") or {}).get("format") for h in shorts]
        used = [(h.get("script") or {}).get("topic_id") for h in history]
        from .agents import load_topics
        from .repeats import avoid
        blocked = avoid(cfg, history, load_topics(cfg))
        script = write_script(cfg, [h["title"] for h in history], log, recent_formats=[f for f in recent if f],
                              used_topics=[t for t in used if t], pending=pending_part2(shorts), blocked=blocked)
    log(f"    Title: {script['title']}")

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    work = resolve(cfg["paths"]["output_dir"]) / f"{stamp}-{_slug(script.get('title_roman') or script['title'])}"
    work.mkdir(parents=True, exist_ok=True)
    (work / "script.json").write_text(json.dumps(script, indent=2, ensure_ascii=False), encoding="utf-8")

    log("2/5 Recording narration...")
    voice_wav = work / "voice.wav"
    cast = [c for c in script.get("cast") or [] if isinstance(c, dict) and c.get("name")]
    durations = narrate(cfg, script["scenes"], voice_wav, cast=cast)
    total = sum(durations)
    if total > v["max_seconds"]:
        speed = cfg["voice"]["speed"] * total / (v["max_seconds"] - 1)
        if speed > 1.35:
            raise RuntimeError(f"Script too long ({total:.0f}s); regenerate")
        if cfg["voice"].get("engine", "kokoro") == "kokoro":
            durations = narrate(cfg, script["scenes"], voice_wav, speed=speed, cast=cast)
        else:  # slow engines (Veena: minutes per line): speed up the finished take instead of re-recording
            from .render import FFMPEG
            import subprocess
            factor = total / (v["max_seconds"] - 1)
            fast = voice_wav.with_name("voice_fast.wav")
            subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-i", str(voice_wav),
                            "-af", f"atempo={factor:.4f}", str(fast)], check=True)
            fast.replace(voice_wav)
            durations = [d / factor for d in durations]
            narrate.speech = [d / factor for d in getattr(narrate, "speech", [])]
        total = sum(durations)
    log(f"    Length: {total:.1f}s")
    if total < v["min_seconds"]:
        raise RuntimeError(f"Script too short ({total:.0f}s); regenerate")

    past_ids = {nid for h in history for nid in h.get("nasa_ids", [])}
    used = set(past_ids)  # each pick is added, so no image or clip repeats across videos
    vis_cfg = cfg.get("visuals") or {}
    story = cfg.get("story") or {}
    shots = None
    if story.get("enabled"):  # storytelling pace: each line cut into 1-3 shots
        shots = split_shots(durations, float(story.get("shot_seconds", 2.4)), int(story.get("max_shots", 3)))
    images = None
    from_stock = False
    if vis_cfg.get("source") == "ai" and not cfg.get("_ai_images_out"):
        log("3/5 Drawing and animating keyframes...")
        from .imagegen import QuotaExhausted
        from .visuals import ai_clips
        try:
            images = ai_clips(cfg, script, durations, work, log, story_shots=shots)
        except QuotaExhausted:
            if vis_cfg.get("quota_fallback") != "stock":
                raise
            cfg["_ai_images_out"] = True
            log("    [Images] free AI image allowance used up; this Short uses stock video footage instead")
    if images is None:
        log("3/5 Fetching visuals...")
        images = stock_shots(cfg, script, shots, work, used) if shots else []
        from_stock = True
        for i, (scene, dur) in enumerate([] if shots else zip(script["scenes"], durations)):
            images.append(pick_visual(scene.get("search") or script["title"], work, i, used, dur,
                                      v["width"], v["height"], title=script.get("visual_title", script["title"]),
                                      cfg=cfg))
    log(f"    {len(images)} full-screen video clip(s)" + (f" for {len(durations)} lines" if shots else ""))
    fresh_ids = sorted(used - past_ids)

    log("4/5 Rendering video...")
    ass = None
    if v.get("captions", True):  # story channels can run without subtitles (narration + picture only)
        ass = work / "captions.ass"
        write_ass(cfg, script["scenes"], durations, ass, speech=getattr(narrate, "speech", None),
                  names=[c["name"] for c in cast])
    def _render():
        if shots:  # storytelling: cut on every shot, dissolve between lines, sound bed follows the lines
            fade = float(story.get("scene_fade", cfg["video"].get("crossfade", 0.4)))
            return render(cfg, work, images, [s["seconds"] for s in shots], voice_wav, ass, work / "short.mp4",
                          fades=shot_fades(shots, fade), bed_durations=durations)
        return render(cfg, work, images, durations, voice_wav, ass, work / "short.mp4")

    video = _render()
    log(f"    Saved: {video}")
    from .qc import check
    problems = check(cfg, video, sum(durations))
    stock = bool(shots) and from_stock and len(images) == len(shots)
    for _ in range(2 if stock else 0):  # dark footage: swap the dark shots for bright ones and render again
        if not any("black picture" in p for p in problems):
            break
        log(f"    [QC] {'; '.join(problems)} -> repairing")
        if not relight_shots(cfg, images, shots, work, used, log):
            break
        fresh_ids = sorted(used - past_ids)
        video = _render()
        problems = check(cfg, video, sum(durations))
    if problems:  # never upload a broken file: the run remakes it (new topic) or a later run fills the slot
        raise RuntimeError("Quality check failed: " + "; ".join(problems))
    log("    [QC] passed: length, 4K picture, sound, no black or frozen stretches")

    record = {
        "title": script["title"],
        "created": datetime.now().isoformat(timespec="seconds"),
        "seconds": round(total, 1),
        "file": str(video),
        "nasa_ids": fresh_ids,
        "script": script,
        "video_id": None,
        "publish_at": None,
        "channel": cfg["channel"]["id"],
    }
    history.append(record)
    _save_history(cfg, history)
    return record


def upload_record(cfg: dict, record: dict, log=print, now: bool = False) -> dict:
    """Upload a made Short; `now` publishes immediately instead of at the next US-time slot."""
    from .upload import next_slot, upload

    history = _load_history(cfg)
    work = Path(record["file"]).parent
    script_file = work / "script.json"
    script = record.get("script") or json.loads(script_file.read_text(encoding="utf-8"))
    sources = "".join(f"\n- {s['title']}: {s['url']}" for s in script.get("sources", []))
    up = cfg["upload"]
    credit = (f"\n\n{up.get('sources_label', 'Sources')}:{sources}" if sources else "") + \
        f"\n\n{up.get('credit', 'Footage: Pixabay (Pixabay Content License).')}"
    series = script.get("series") or {}
    links = ""
    if series.get("part") == 1 and up.get("part1_note"):
        links = f"\n\n{up['part1_note']}"
    elif series.get("part") == 2 and series.get("part1_video_id"):
        links = f"\n\n{up.get('part2_note', 'Part 1')}: https://youtube.com/shorts/{series['part1_video_id']}"
    roman = f"\n{script['title_roman']}" if script.get("title_roman") else ""  # Hinglish search words
    if up.get("episode_label"):  # franchise numbering, e.g. "Andhera File #12" (returning viewers find their place)
        n = 1 + sum(1 for h in history if h.get("video_id") and h.get("kind", "short") == "short")
        roman = f"\n\n{up['episode_label'].format(n=n)}{roman}"
    meta = {
        "title": f"{script['title']} #shorts",
        "description": (f"{script['description']}{roman}{links}{credit}\n\n"
                        f"{up.get('hashtags', '#shorts #space #science')}"),
        "tags": script["tags"] + [t for t in up.get("extra_tags", []) if t not in script["tags"]],
    }
    taken = {h["publish_at"] for h in history if h.get("publish_at")}
    slot = None if now else next_slot(cfg, taken)
    log("5/5 Uploading to YouTube...")
    video_id = upload(cfg, record["file"], meta, slot)
    scheduled = cfg["upload"]["privacy"] == "public" and slot is not None
    public_now = cfg["upload"]["privacy"] == "public" and slot is None
    for h in history:
        if h["file"] == record["file"]:
            h["video_id"] = video_id
            # published-now Shorts keep their time too, so a missed slot counts as filled
            when_public = datetime.now().astimezone().isoformat() if public_now else None
            h["publish_at"] = slot.isoformat() if scheduled else when_public
            record = h
    _save_history(cfg, history)
    if cfg["upload"].get("delete_after_upload", True):
        shutil.rmtree(work, ignore_errors=True)  # it's on YouTube now; script/metadata are in history
    when = f"goes public {slot:%a %d %b %H:%M %Z}" if scheduled else f"uploaded as {cfg['upload']['privacy']}"
    log(f"    https://youtube.com/shorts/{video_id} ({when})")
    return record
