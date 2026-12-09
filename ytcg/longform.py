"""Weekly long-form video (8-10 min, 4K 16:9): the main ad-revenue format.

    Planner -> Researcher (4-5 Wikipedia articles) -> Outliner (6 chapters)
            -> for each chapter: Writer -> Fact-Checker <-> Editor
    -> narration per chapter -> 4K footage per scene -> chapter segments (crossfades, fade between chapters)
    -> concat -> thumbnail + YouTube chapters in the description -> scheduled public upload.

Writing chapter by chapter keeps every LLM reply small enough for the free tier and lets the
fact-checker look at ~200 words at a time instead of a whole 1,300-word script.
"""
import json
import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Callable

from .agents import (CHECKER, EDITOR, _candidates, _clean, _fmt_facts, _similar, banned_opener, load_topics,
                     to_us_units)
from .config import resolve
from .llm import chat_json
from .render import FFMPEG, render
from .research import wikipedia
from .store import load_history, save_history
from .thumbnail import make_thumbnail
from .visuals import pick_visual
from .voice import narrate

PLANNER = """You plan the weekly long-form video (8-10 minutes) for a YouTube channel.
Channel: What If Cosmos. Concept: {concept}. Audience: {audience}.
Pick ONE big, gripping "What if...?" or "What happens when...?" question about space or physics that can carry
a 9-minute story with a clear arc (setup -> escalating consequences -> surprising payoff). It must be clearly
different from every past video below.

Past videos:
{past}

Return JSON: {{"topic": "...", "title": "max 70 char curiosity title, no hashtags, no clickbait lies",
"thumb_text": "2-4 punchy words for the thumbnail, e.g. EARTH WITHOUT A MOON",
"angle": "two sentences on the story arc and the payoff",
"wiki_queries": ["4 or 5 Wikipedia article searches that together contain the facts needed"]}}"""

RESEARCHER = """You are a research assistant for a 9-minute science video. Topic: {topic}. Angle: {angle}.
From the SOURCE TEXTS below only, extract 25 to 35 short, concrete, surprising facts useful for this video.
Copy numbers exactly as written. Do not add anything that is not in the texts.

{sources}

Return JSON: {{"facts": [{{"id": 1, "fact": "...", "source": <source number>}}]}}"""

OUTLINER = """You are the head writer of a science YouTube channel. Plan a {n}-chapter, 9-minute video.
Title: {title}
Angle: {angle}

Verified facts:
{facts}

Chapter 1 is a 30-second cold open: the most dramatic moment of the scenario, then the promise of the video.
The middle chapters escalate - each one a new, bigger consequence or reveal. The last chapter delivers the payoff
and the twist, then asks viewers a question for the comments.
Assign each chapter the fact ids it will use (facts may be reused sparingly).

Return JSON: {{"chapters": [{{"title": "short chapter title (2-6 words)", "goal": "what this chapter shows",
"fact_ids": [1, 2]}}]}}"""

WRITER = """You write narration for chapter {num} of {total} of a 9-minute YouTube video. Audience: {audience}.
Video title: {title}
Chapter: {chapter} - {goal}
Previous chapter ended with: "{previous}"

You may ONLY use these verified facts (cite them by id):
{facts}

Rules:
- {words} words in total, split into {scenes} scenes. Each scene is 1-2 spoken sentences (12-28 words).
- Cinematic documentary tone, plain American English, speak to the viewer as "you". Vivid, visual language.
- Never start any scene with "Imagine", "Picture this", "Have you ever", "Ever wondered", "Did you know",
  "What if", "In a world", "Let's" or "Today" - overused clichés. Open mid-action, like a film.
- Flow naturally from the previous chapter; no recap, no "in this chapter".
- Every scene moves the story forward; no filler, no repetition.
- American units: miles, mph, degrees Fahrenheit (1 km = 0.62 miles; round sensibly).
- Never calculate new numbers; only use numbers that appear in the facts. Describe hypothetical effects
  qualitatively. Hypothetical consequences must follow from the facts or textbook physics.
- {ending}
- "search" is 1-3 plain words for cinematic, realistic stock VIDEO footage of this scene (e.g. "earth orbit",
  "full moon", "ocean waves", "volcano eruption", "rocket launch", "galaxy stars", "storm clouds", "night sky").
  Common visual words that footage libraries tag; not mission names or obscure objects.
- No hashtags, emojis or stage directions.
{feedback}
Return JSON: {{"scenes": [{{"text": "...", "search": "...", "fact_ids": [1]}}]}}"""

META = """Write YouTube metadata for this video. Audience: {audience}.
Title: {title}
Chapters: {chapters}

Return JSON: {{"description": "3-4 sentence hook-first description (no timestamps, no hashtags)",
"tags": ["12-15 lowercase search tags"]}}"""


def _pack(cfg) -> dict:
    """The channel's long-form prompts (`long.prompts`): the space defaults above, or a story channel's own."""
    names = ("PLANNER", "RESEARCHER", "OUTLINER", "WRITER", "META", "CHECKER", "EDITOR")
    if cfg["long"].get("prompts") == "myth":
        from . import prompts_myth as m
        return {n: getattr(m, f"LONG_{n}", None) or getattr(m, n) for n in names}
    return {n: globals()[n] for n in names}


def _units(cfg, text: str) -> str:
    return to_us_units(text) if cfg.get("script", {}).get("units", "us") == "us" else text


def _fmt_ts(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def _research(cfg, plan, log) -> tuple[list[dict], list[dict]]:
    sources = []
    for q in [*plan.get("topic_wiki", []), *plan.get("wiki_queries", [])][:5]:
        try:
            page = wikipedia(q, max_chars=6000)
        except Exception as e:
            log(f"    [Researcher] Wikipedia lookup failed for '{q}': {e}")
            continue
        if page and page["url"] not in {s["url"] for s in sources}:
            sources.append(page)
    if len(sources) < 2:
        raise RuntimeError("Researcher found too few sources for a long video")
    text = "\n\n".join(f"SOURCE {i + 1}: {s['title']}\n{s['text']}" for i, s in enumerate(sources))
    facts = chat_json(cfg, "Reply with JSON only.", _pack(cfg)["RESEARCHER"].format(
        topic=plan["topic"], angle=plan.get("angle", ""), sources=text), temperature=0.2, role="researcher")
    facts = [f for f in facts.get("facts", []) if str(f.get("fact", "")).strip()]
    log(f"    [Researcher] {len(facts)} facts from: " + ", ".join(s["title"] for s in sources))
    if len(facts) < 12:
        raise RuntimeError("Too few facts for a long video")
    return sources, facts


def _check_chapter(cfg, facts, scenes, log) -> list[str]:
    verdict = chat_json(cfg, "Reply with JSON only.", _pack(cfg)["CHECKER"].format(
        facts=_fmt_facts(facts), script=json.dumps({"scenes": [s["text"] for s in scenes]}, indent=1),
    ), temperature=0.1, role="checker")
    return [f"Scene {c.get('scene')}: \"{c.get('claim')}\" is not accurate. Fix: {c.get('fix')}"
            for c in verdict.get("claims") or [] if c.get("ok") is not True]


def _write_chapter(cfg, plan, facts, chapter, num, total, previous, log) -> list[dict]:
    lf, P = cfg["long"], _pack(cfg)
    cast = "\n".join(f"- {c['name']}: {c.get('look', '')}" for c in plan.get("cast") or []) or "- (none)"
    first, last = num == 1, num == total
    words = "70-100" if first else lf["chapter_words"]
    n_scenes = "4-6" if first else "7-11"
    ending = ("End on a line that makes the viewer need to keep watching." if not last else
              "End with one short question for the comments, then one line inviting viewers to subscribe "
              f"to {lf.get('subscribe_line', 'What If Cosmos for a new what-if every day')}.")
    feedback, scenes = "", []
    for attempt in range(3):  # structural redrafts
        out = chat_json(cfg, "Reply with JSON only.", P["WRITER"].format(cast=cast,
            num=num, total=total, audience=cfg["channel"]["audience"], title=plan["title"],
            chapter=chapter["title"], goal=chapter.get("goal", ""), previous=previous or "(this is the start)",
            facts=_fmt_facts(facts), words=words, scenes=n_scenes, ending=ending,
            feedback=f"\nYour previous draft was rejected: {feedback}\n" if feedback else ""), role="writer")
        scenes = [{"text": _units(cfg, _clean(s.get("text", ""))),
                   "search": _clean(s.get("search", "")) or cfg["channel"].get("fallback_search", "space"),
                   **({"visual": _clean(s["visual"])} if s.get("visual") else {}),
                   **({"motion": _clean(s["motion"])} if s.get("motion") else {})}
                  for s in out.get("scenes", []) if _clean(s.get("text", ""))]
        count = sum(len(s["text"].split()) for s in scenes)
        lo, hi = map(int, words.split("-"))
        cliche = [i + 1 for i, s in enumerate(scenes) if banned_opener(s["text"], cfg)]
        if len(scenes) >= 3 and lo * 0.8 <= count <= hi * 1.25 and not cliche:
            break
        feedback = (f"it had {len(scenes)} scenes and {count} words; write {n_scenes} scenes and {words} words."
                    + (f" Scenes {cliche} start with a banned cliché (Imagine/What if/...)." if cliche else ""))
    for round_ in range(cfg["long"]["max_fix_rounds"]):
        problems = _check_chapter(cfg, facts, scenes, log)
        if not problems:
            log(f"    [Chapter {num}] '{chapter['title']}': {len(scenes)} scenes, fact-checked")
            return scenes
        log(f"    [Chapter {num}] {len(problems)} issue(s), editing (round {round_ + 1})")
        numbered = "\n".join(f"{i + 1}. {s['text']}" for i, s in enumerate(scenes))
        edits = chat_json(cfg, "Reply with JSON only.", P["EDITOR"].format(
            facts=_fmt_facts(facts), scenes=numbered, feedback="\n".join(f"- {p}" for p in problems),
        ), temperature=0.4, role="editor").get("edits", [])
        for e in edits:
            try:
                idx = int(e.get("scene")) - 1
            except (TypeError, ValueError):
                continue
            if 0 <= idx < len(scenes) and str(e.get("text", "")).strip():
                scenes[idx]["text"] = _units(cfg, _clean(e["text"]))
    # Still flagged after the fix rounds: drop only the scenes that remain inaccurate.
    bad = {int(m) - 1 for p in _check_chapter(cfg, facts, scenes, log) for m in re.findall(r"^Scene (\d+)", p)}
    kept = [s for i, s in enumerate(scenes) if i not in bad]
    if len(kept) < 3:
        raise RuntimeError(f"Chapter {num} could not be fact-checked")
    log(f"    [Chapter {num}] '{chapter['title']}': dropped {len(bad)} unverified scene(s), {len(kept)} kept")
    return kept


def write_long_script(cfg: dict, past_titles: list[str], log: Callable[[str], None] = print,
                      used_topics: list[str] | None = None, blocked: dict | None = None) -> dict:
    from .repeats import prompt_note, repeats
    lf, P = cfg["long"], _pack(cfg)
    blocked = blocked or {}
    topics = [] if cfg["channel"].get("topic_source") == "live" else load_topics(cfg)
    used = set(used_topics or [])
    for _ in range(5):
        cands = _candidates(topics, used, {"categories": ["warrior", "astra", "curse_boon"]}, k=15,
                            banned_characters=set(blocked.get("characters") or ())) if topics else []
        listing = "\n".join(f"- id={t['id']} | {t['name']} | {t.get('category', '')} | {t.get('hook', '')}"
                             for t in cands)
        plan = chat_json(cfg, "Reply with JSON only.", P["PLANNER"].format(
            concept=cfg["channel"]["concept"], audience=cfg["channel"]["audience"], candidates=listing,
            past=("\n".join(f"- {t}" for t in past_titles[-80:]) or "- (none)") + prompt_note(blocked)),
            temperature=1.0, role="planner")
        picked = next((t for t in cands if t["id"] == plan.get("topic_id")), None)
        if picked:
            plan["topic_wiki"] = picked.get("wiki", [])
        dup = repeats(plan.get("title", ""), blocked)
        if dup:
            log(f"    [Planner] {plan.get('title')}  (repeats {', '.join(sorted(dup))}, retrying)")
            continue
        if plan.get("title") and max((_similar(plan["title"], t) for t in past_titles), default=0) < 0.6:
            break
    else:
        raise RuntimeError("No fresh topic for the long film: every idea repeated a recent subject")
    log(f"    [Planner] {plan['title']}")
    sources, facts = _research(cfg, plan, log)
    outline = chat_json(cfg, "Reply with JSON only.", P["OUTLINER"].format(
        n=lf["chapters"], title=plan["title"], angle=plan.get("angle", ""), facts=_fmt_facts(facts),
    ), temperature=0.6, role="story").get("chapters", [])[:lf["chapters"]]
    if len(outline) < 4:
        raise RuntimeError("Outline too short")
    log("    [Outliner] " + " | ".join(c["title"] for c in outline))
    chapters, previous = [], ""
    for i, ch in enumerate(outline, 1):
        scenes = _write_chapter(cfg, plan, facts, ch, i, len(outline), previous, log)
        chapters.append({"title": _clean(ch["title"]), "scenes": scenes})
        previous = scenes[-1]["text"]
    meta = chat_json(cfg, "Reply with JSON only.", P["META"].format(
        audience=cfg["channel"]["audience"], title=plan["title"],
        chapters=", ".join(c["title"] for c in chapters)), temperature=0.5, role="planner")
    return {
        "title": _clean(plan["title"])[:90],
        "thumb_text": _clean(plan.get("thumb_text") or plan["title"]).upper()[:40],
        "chapters": chapters,
        "description": _clean(meta.get("description", "")),
        "tags": [_clean(t).lower() for t in meta.get("tags", []) if _clean(t)][:15],
        "sources": [{"title": s["title"], "url": s["url"]} for s in sources],
        "cast": [c for c in plan.get("cast") or [] if isinstance(c, dict) and c.get("name")][:4],
        "topic_id": plan.get("topic_id"),
    }


def _long_avoid(cfg: dict, history: list[dict]) -> dict:
    """Subjects/characters a long film may not repeat. A live-news channel's films still avoid recent subjects."""
    from .repeats import avoid
    if cfg["channel"].get("topic_source") == "live":
        return avoid({**cfg, "channel": {**cfg["channel"], "topic_source": None}}, history, [])
    return avoid(cfg, history, load_topics(cfg))


def make_long(cfg: dict, log=print) -> dict:
    lf = cfg["long"]
    history = load_history(cfg)
    log("1/5 Agents writing the long-form script...")
    script = write_long_script(cfg, [h["title"] for h in history], log,
                               used_topics=[(h.get("script") or {}).get("topic_id") for h in history],
                               blocked=_long_avoid(cfg, history))
    words = sum(len(s["text"].split()) for c in script["chapters"] for s in c["scenes"])
    log(f"    Title: {script['title']} ({len(script['chapters'])} chapters, {words} words)")

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    slug = re.sub(r"[^a-z0-9]+", "-", script["title"].lower()).strip("-")[:50]
    work = resolve(cfg["paths"]["output_dir"]) / f"long-{stamp}-{slug}"
    work.mkdir(parents=True, exist_ok=True)
    (work / "script.json").write_text(json.dumps(script, indent=2), encoding="utf-8")

    ai = (lf.get("visuals_source") or cfg.get("visuals", {}).get("source")) == "ai"
    # AI channels animate at render_size (1080p: the keyframes are ~1344x768) and upscale the final to 4K.
    rw, rh = lf.get("render_size") or [lf["width"], lf["height"]]
    video = {"width": rw, "height": rh, "crossfade": lf["crossfade"], "preset": lf["preset"], "crf": lf["crf"],
             "output_size": [lf["width"], lf["height"]] if [rw, rh] != [lf["width"], lf["height"]] else None,
             **({"ambience_volume": lf["ambience_volume"]} if lf.get("ambience_volume") else {})}
    refs, n_scenes = {}, sum(len(c["scenes"]) for c in script["chapters"])
    budget = lf.get("max_images") or n_scenes
    if ai:
        from .visuals import ai_scene_clips, cast_refs, title_seed
        seed = title_seed(script["title"])
        refs = cast_refs(cfg, script.get("cast") or [], seed, work, log)
        log(f"    {n_scenes} scenes, up to {min(budget, n_scenes)} AI keyframes")
    used = {nid for h in history for nid in h.get("nasa_ids", [])}
    past = set(used)
    segments, starts, t = [], [], 0.0
    for ci, chapter in enumerate(script["chapters"]):
        log(f"2-4/5 Chapter {ci + 1}/{len(script['chapters'])}: narration, footage, render...")
        cdir = work / f"ch{ci:02d}"
        cdir.mkdir(exist_ok=True)
        durations = narrate(cfg, chapter["scenes"], cdir / "voice.wav", speed=lf["voice_speed"])
        durations[-1] += lf["chapter_pause"]  # a breath of picture before the next chapter fades in
        if ai:  # this chapter's share of the keyframe budget
            share = max(2, round(budget * len(chapter["scenes"]) / n_scenes))
            clips = ai_scene_clips(cfg, [s.get("visual") or s["text"] for s in chapter["scenes"]], durations, cdir,
                                   title=script["title"], cast=script.get("cast") or [], width=rw, height=rh,
                                   image_size=lf.get("image_size", [1344, 768]), refs=refs, max_images=share,
                                   seed=seed + 1000 * ci, real_video=False, log=log)  # TODO one GPU batch per film
        else:
            clips = [pick_visual(s["search"], cdir, i, used, d, lf["width"], lf["height"], title=script["title"])
                     for i, (s, d) in enumerate(zip(chapter["scenes"], durations))]
        seg = render(cfg, cdir, clips, durations, cdir / "voice.wav", None, work / f"segment_{ci:02d}.mp4",
                     video=video, edge_fade=lf["chapter_fade"])
        for c in clips:  # raw clips are big; keep only the rendered segment (and the keyframes, for the thumbnail)
            c.unlink(missing_ok=True)
        segments.append(seg)
        starts.append(t)
        t += sum(durations)

    log("4/5 Joining chapters...")
    (work / "segments.txt").write_text("".join(f"file '{s.name}'\n" for s in segments), encoding="utf-8")
    out = work / "long.mp4"
    proc = subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
                           "-i", "segments.txt", "-c", "copy", "-movflags", "+faststart", out.name],
                          cwd=work, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"concat failed: {proc.stderr[-1500:]}")
    for s in segments:
        s.unlink(missing_ok=True)
    thumb = make_thumbnail(out, script["thumb_text"], work / "thumbnail.jpg", at=min(6.0, t / 2),
                           logo=cfg["channel"].get("thumb_logo", "assets/branding/logo.png"))
    script["chapter_starts"] = [round(s, 1) for s in starts]
    (work / "script.json").write_text(json.dumps(script, indent=2), encoding="utf-8")
    log(f"    Saved: {out} ({t / 60:.1f} min)")
    from .qc import check
    lf = cfg["long"]
    # The dissolves between chapters overlap, so the film runs ~1 s per chapter shorter than the chapters added up:
    # allow 3 % (a truncated film is minutes short, not seconds).
    problems = check(cfg, out, t, size=(lf.get("width", 3840), lf.get("height", 2160)), tolerance=max(2.5, 0.03 * t))
    if problems:  # never upload a broken film; the command's second attempt makes it again
        raise RuntimeError("Quality check failed: " + "; ".join(problems))
    log("    [QC] passed")

    record = {"title": script["title"], "created": datetime.now().isoformat(timespec="seconds"),
              "seconds": round(t, 1), "file": str(out), "nasa_ids": sorted(used - past), "script": script,
              "video_id": None, "publish_at": None, "kind": "long", "thumbnail": str(thumb)}
    history.append(record)
    save_history(cfg, history)
    return record


def upload_long(cfg: dict, record: dict, log=print, now: bool = False, on_date: str | None = None) -> dict:
    """now=True publishes at once (a make-up film for a missed slot) instead of the next weekly slot.
    on_date="YYYY-MM-DD" schedules it for that day at `long.publish_time` (US Eastern)."""
    from datetime import datetime, timezone

    from .upload import next_weekly_slot, upload

    script = record["script"]
    chapters = "\n".join(f"{_fmt_ts(s)} {c['title']}"
                         for s, c in zip(script["chapter_starts"], script["chapters"]))
    sources = "".join(f"\n- {s['title']}: {s['url']}" for s in script.get("sources", []))
    description = (f"{script['description']}\n\nChapters:\n{chapters}"
                   f"\n\nSubscribe to {cfg['long'].get('subscribe_line', 'What If Cosmos for a new space what-if every day')}."
                   f"{f'{chr(10)}{chr(10)}Sources:{sources}' if sources else ''}"
                   f"\n\n{cfg['upload'].get('credit', 'Footage: Pixabay (Pixabay Content License).')}"
                   f"\n\n{cfg['long'].get('hashtags', '#space #science #whatif')}")
    history = load_history(cfg)
    taken = {h["publish_at"] for h in history if h.get("publish_at") and h.get("kind") == "long"}
    slot = None if now else next_weekly_slot(cfg, taken)
    if on_date and not now:
        from zoneinfo import ZoneInfo
        hh, mm = map(int, cfg["long"]["publish_time"].split(":"))
        slot = datetime.fromisoformat(on_date).replace(hour=hh, minute=mm,
                                                       tzinfo=ZoneInfo(cfg["upload"]["schedule_timezone"]))
        if slot <= datetime.now(timezone.utc):
            slot = None  # that time has already passed: publish at once
    log("5/5 Uploading the long-form video to YouTube...")
    thumb = Path(record.get("thumbnail") or Path(record["file"]).parent / "thumbnail.jpg")
    video_id = upload(cfg, record["file"], {"title": script["title"], "description": description,
                                            "tags": script["tags"]}, slot,
                      playlist=cfg["long"]["playlist"], thumbnail=thumb if thumb.exists() else None)
    scheduled = cfg["upload"]["privacy"] == "public"
    for h in history:
        if h["title"] == record["title"] and h["created"] == record["created"]:
            h["video_id"] = video_id
            h["publish_at"] = ((slot or datetime.now(timezone.utc)).isoformat()) if scheduled else None
            record = h
    save_history(cfg, history)
    if cfg["upload"].get("delete_after_upload", True):
        shutil.rmtree(Path(record["file"]).parent, ignore_errors=True)
    when = "public now" if scheduled and slot is None else f"goes public {slot:%a %d %b %H:%M %Z}" if scheduled else f"uploaded as {cfg['upload']['privacy']}"
    log(f"    https://youtu.be/{video_id} ({when})")
    return record
