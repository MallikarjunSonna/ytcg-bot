"""One end-to-end run: script -> voice -> visuals -> captions -> video -> upload."""
import json
import re
import shutil
from datetime import datetime
from pathlib import Path

from .captions import write_ass
from .config import resolve
from .render import render
from .store import load_history as _load_history, save_history as _save_history
from .agents import write_script
from .visuals import pick_visual
from .voice import narrate


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:50]


def make_short(cfg: dict, log=print, script: dict | None = None) -> dict:
    """Make one Short. `script` skips writing (used for the best Critic-rejected script as a last resort)."""
    history = _load_history(cfg)
    v = cfg["video"]

    if script is None:
        log("1/5 Agents writing script...")
        recent = [(h.get("script") or {}).get("format") for h in history if h.get("kind", "short") == "short"]
        script = write_script(cfg, [h["title"] for h in history], log, recent_formats=[f for f in recent if f])
    log(f"    Title: {script['title']}")

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    work = resolve(cfg["paths"]["output_dir"]) / f"{stamp}-{_slug(script['title'])}"
    work.mkdir(parents=True, exist_ok=True)
    (work / "script.json").write_text(json.dumps(script, indent=2), encoding="utf-8")

    log("2/5 Recording narration...")
    voice_wav = work / "voice.wav"
    durations = narrate(cfg, script["scenes"], voice_wav)
    total = sum(durations)
    if total > v["max_seconds"]:
        speed = cfg["voice"]["speed"] * total / (v["max_seconds"] - 1)
        if speed > 1.35:
            raise RuntimeError(f"Script too long ({total:.0f}s); regenerate")
        durations = narrate(cfg, script["scenes"], voice_wav, speed=speed)
        total = sum(durations)
    log(f"    Length: {total:.1f}s")
    if total < v["min_seconds"]:
        raise RuntimeError(f"Script too short ({total:.0f}s); regenerate")

    log("3/5 Fetching visuals...")
    past_ids = {nid for h in history for nid in h.get("nasa_ids", [])}
    used = set(past_ids)  # each pick is added, so no image or clip repeats across videos
    images = []
    for i, (scene, dur) in enumerate(zip(script["scenes"], durations)):
        images.append(pick_visual(scene.get("search") or script["title"], work, i, used, dur,
                                  v["width"], v["height"], title=script["title"]))
    log(f"    {len(images)} full-screen video clip(s)")
    fresh_ids = sorted(used - past_ids)

    log("4/5 Rendering video...")
    ass = work / "captions.ass"
    write_ass(cfg, script["scenes"], durations, ass)
    video = render(cfg, work, images, durations, voice_wav, ass, work / "short.mp4")
    log(f"    Saved: {video}")

    record = {
        "title": script["title"],
        "created": datetime.now().isoformat(timespec="seconds"),
        "seconds": round(total, 1),
        "file": str(video),
        "nasa_ids": fresh_ids,
        "script": script,
        "video_id": None,
        "publish_at": None,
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
    credit = (f"\n\nSources:{sources}" if sources else "") + \
        "\n\nFootage: Pixabay (Pixabay Content License)."
    meta = {
        "title": f"{script['title']} #shorts",
        "description": f"{script['description']}{credit}\n\n#shorts #space #science",
        "tags": script["tags"],
    }
    taken = {h["publish_at"] for h in history if h.get("publish_at")}
    slot = None if now else next_slot(cfg, taken)
    log("5/5 Uploading to YouTube...")
    video_id = upload(cfg, record["file"], meta, slot)
    scheduled = cfg["upload"]["privacy"] == "public" and slot is not None
    for h in history:
        if h["file"] == record["file"]:
            h["video_id"] = video_id
            h["publish_at"] = slot.isoformat() if scheduled else None
            record = h
    _save_history(cfg, history)
    if cfg["upload"].get("delete_after_upload", True):
        shutil.rmtree(work, ignore_errors=True)  # it's on YouTube now; script/metadata are in history
    when = f"goes public {slot:%a %d %b %H:%M %Z}" if scheduled else f"uploaded as {cfg['upload']['privacy']}"
    log(f"    https://youtube.com/shorts/{video_id} ({when})")
    return record
