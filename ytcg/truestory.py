"""True-story Shorts (India channel): real facts -> a gripping Hindi story -> one human-like take -> real 4K footage.

Every line is split into beats: the words spoken and what the viewer sees while they are spoken. Gemini looks at
contact sheets of real Pixabay footage and picks the clip for each beat, says where the subject stands (so the
vertical crop is composed), and the pictures are cut exactly on the narrator's words.
"""
import difflib
import io
import json
import logging
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
import requests
import soundfile as sf
import yaml
from PIL import Image, ImageDraw

from . import gemini
from .config import resolve
from .render import FFMPEG
from .research import wikipedia
from .store import load_history, save_history

RULES = """You write YouTube Shorts for an Indian audience: TRUE stories and real wonders, explained by a professional presenter
who knows the subject deeply and is genuinely interested in it. She sounds like a real expert talking, never like an actor.

LANGUAGE: clear, natural spoken Hindi in Devanagari, addressing the viewer as "आप", with common English words also in Devanagari
(साइंटिस्ट्स, रिकॉर्ड, स्टेशन). Never bookish or textbook Hindi, never slang ("यार", "भाई", "अरे"), never translated-sounding English.

HOW SHE TALKS
- Each thought leads to the next: "क्योंकि", "यानी", "वजह सीधी है", "इसे ऐसे समझिए", "लेकिन". She always gives the reason behind a fact.
- Concrete and precise. The facts are the surprise, so no hype, no gasps, no exaggeration and no "!" at all.
- Connected sentences of different lengths, not a list of tiny fragments.
- NEVER line after line ending in "जाता है / होता है / करता है": at most 4 lines in the whole script may end in "है" or "हैं".
- At most one question to the viewer. An animal, place or thing never speaks as "I". No "...".

CRAFT
- Line 1 drops the viewer into a strange, concrete moment that raises a question. No greeting, no "kya aap jaante
  hain", no "imagine", no "aaj hum".
- Withhold the answer. Each line answers one small question and opens a bigger one.
- Teach something real and worth repeating to a friend: explain the WHY or HOW inside the story in simple words.
- A turn near the end that changes how the viewer sees everything before it.
- The last line is quiet, memorable and turns to the viewer or their own life. Never a flat summary, never "like/subscribe".
- Every fact must be in the SOURCE. If the source calls it a claim or a legend, say so ("kehte hain").
  Do not invent numbers, dates, feelings, dialogue or scenes.

EXAMPLE of the standard to reach (do not reuse it):
इस पंछी के पास रुकने का कोई रास्ता नहीं, क्योंकि नीचे खुला समंदर है, और ये तैर नहीं सकता।
यानी पानी में उतरा, तो बचना लगभग नामुमकिन।
इसका नाम है गॉडविट, ये अलास्का से उड़कर, बिना रुके, दुनिया के दूसरे छोर तक पहुँचता है।
तैयारी उड़ान से पहले शुरू होती है।
पहले ये लगातार खाता है, ताकि शरीर की चर्बी, पूरे सफ़र का ईंधन बने।
फिर वो होता है, जो वाक़ई हैरान करता है, इसका पेट सिकुड़ जाता है।
वजह सीधी है, रास्ते में खाना मिलेगा नहीं, तो वो वज़न ढोना क्यों? इसके बाद शुरू होती है उड़ान, दिन, रात, तूफ़ान, सब पार करते हुए, ग्यारह दिन में, साढ़े तेरह हज़ार किलोमीटर, बिना खाए, बिना पानी पिए।
आपको लगेगा, ये किसी अनुभवी पंछी का रिकॉर्ड होगा, लेकिन ये सिर्फ़ कुछ महीने का था, और ये उसकी पहली लंबी उड़ान थी।
शायद उसे किसी ने बताया ही नहीं था, कि ये नामुमकिन है।"""

SHAPE = """Return JSON:
{"title": "Hindi/Hinglish title in Devanagari, max 60 characters, curiosity without lying, no emoji, no hashtag",
 "title_roman": "the same title in Roman Hinglish for search",
 "description": "2 short Hindi sentences that tease the story",
 "tags": ["8-12 search tags, Hindi and English"],
 "beats": [{"say": "the exact Hindi words spoken during this shot",
            "see": "what the viewer sees, in English: one simple, real, filmable subject",
            "search": ["3 stock-footage searches of 1-3 common English words, most exact first"]}]}
BEATS: 15 to 18 beats, 4 to 14 words each; together they are the whole script: 130 to 150 words in
all, never more (leave out side facts and keep the one thread that grips). Split at natural pauses. Footage is real stock video: ask for things that are commonly filmed (animals, sea, sky, forest,
city, hands, silhouettes, old streets, machines), never a named person, a logo, or an event nobody filmed. When the
exact thing is unlikely to exist, choose a strong image with the same mood. Vary scale: wide, close, detail. The
first beat's picture must stop a scrolling thumb."""


def _bank(cfg: dict) -> list[dict]:
    return yaml.safe_load(resolve(cfg["channel"]["topic_bank"]).read_text(encoding="utf-8"))


def _written(cfg: dict) -> dict:
    """Stories already written and checked by hand, by topic id."""
    path = cfg["channel"].get("story_bank")
    return (yaml.safe_load(resolve(path).read_text(encoding="utf-8")) or {}) if path else {}


def pick_topic(cfg: dict, history: list[dict]) -> dict:
    """The next unused topic, from the kind of story that was told least recently."""
    past = [(h.get("script") or {}) for h in history]
    used = {p.get("topic_id") for p in past}
    fresh = [t for t in _bank(cfg) if t["id"] not in used and t["id"] not in cfg.get("_failed_topics", ())]
    if not fresh:
        raise RuntimeError("Every topic in the bank is used: add more to " + cfg["channel"]["topic_bank"])
    # mostly nature: at most 2 stories about people in any 7 days
    people = {t["id"] for t in _bank(cfg) if t.get("people")}
    if sum(p.get("topic_id") in people for p in past[-6:]) >= 2:
        fresh = [t for t in fresh if t["id"] not in people] or fresh
    ready = [t for t in fresh if t["id"] in _written(cfg)]
    fresh = ready or fresh  # hand-written stories first; the automatic writer takes over after them
    order = [p.get("format") for p in past]
    last = {k: max((i for i, f in enumerate(order) if f == k), default=-1) for k in {t["kind"] for t in fresh}}
    kind = min(last, key=lambda k: (last[k], next(i for i, t in enumerate(fresh) if t["kind"] == k)))
    return next(t for t in fresh if t["kind"] == kind)


def _words(script: dict) -> int:
    return sum(len(b["say"].split()) for b in script["beats"])


def _shape_problems(s: dict) -> list[str]:
    out = []
    beats = s.get("beats") or []
    if not all(isinstance(b, dict) and b.get("say") and b.get("see") and b.get("search") for b in beats):
        return ["every beat needs say, see and search"]
    n = _words(s)
    if not 120 <= n <= 160:
        out.append(f"the script has {n} words; it must have 130 to 150: " +
                   (f"cut at least {n - 148} words, drop whole side facts" if n > 160 else "add what makes it grip"))
    if not 13 <= len(beats) <= 22:
        out.append(f"{len(beats)} beats; there must be 15 to 18")
    if any(len(b["say"].split()) > 17 for b in beats):
        out.append("a beat has more than 16 words: split it")
    text = " ".join(b["say"] for b in beats)
    if "!" in text:
        out.append("remove every exclamation mark")
    if re.search(r"(^|\s)(यार|भाई साहब|अरे)([\s,]|$)", text):
        out.append("no slang such as यार or अरे: she is a professional")
    flat = sum(bool(re.search(r"(है|हैं)[\s।,.!?]*$", b["say"])) for b in beats)
    if flat > 5:  # line after line of "जाता है, होता है" sounds read out by a robot
        out.append(f"{flat} beats end in है/हैं: reword until at most 4 do")
    if not s.get("title") or len(s["title"]) > 75:
        out.append("title missing or longer than 60 characters")
    return out


def _write(cfg: dict, prompt: str, temperature: float) -> dict:
    """Gemini writes; if every Gemini model is busy, the open models Cosmos uses take over (same checks apply)."""
    try:
        return gemini.ask_json(prompt, models=gemini.THINKERS[:4], temperature=temperature, creative=True)
    except RuntimeError as e:
        from .llm import chat_json
        logging.getLogger(__name__).warning("Backup writer: %s", e)
        return chat_json(cfg, "You are a master Hindi storyteller. Reply with JSON only.", prompt, temperature, role="writer")


def write_story(cfg: dict, topic: dict, log=print) -> dict:
    """Research -> write -> independent check against the source -> rewrite until it passes."""
    sources = [w for w in (wikipedia(q, 14000) for q in topic["wiki"]) if w]
    if not sources:
        raise RuntimeError(f"No source found for {topic['id']}")
    facts = "\n\n".join(f"SOURCE: {w['title']}\n{w['text']}" for w in sources)
    ask = f"{RULES}\n\nTOPIC: {topic['angle']}\n\n{facts}\n\n{SHAPE}"
    lessons = cfg.get("_insights")
    if lessons:
        ask += f"\n\nWHAT THIS CHANNEL'S VIEWERS WATCHED (learn from it, facts still come first):\n{lessons}"
    ready = _written(cfg).get(topic["id"])
    if ready:
        beats = [dict(zip(("say", "see", "search", "clips"), (x.strip() for x in b.split("|")))) for b in ready["beats"]]
        for b in beats:
            b["search"] = [q.strip() for q in b["search"].split(";")]
            b["clips"] = re.findall(r"px\d+", b.get("clips", ""))
        log(f"    Hand-written story, {len(beats)} beats")
        return {**ready, "beats": beats, "topic_id": topic["id"], "format": topic["kind"],
                "sources": [{k: w[k] for k in ("title", "url")} for w in sources]}
    script, notes, best = None, [], None
    for round_ in range(6):
        if not notes:
            script = _write(cfg, ask, 0.9)
        else:  # an editor repairs the draft; asking for a new one would lose what already works
            script = _write(cfg, "You are a precise Hindi script editor. Edit this YouTube Short, given as JSON.\n\n"
                            f"DRAFT:\n{json.dumps(script, ensure_ascii=False)}\n\nDO THIS:\n- " + "\n- ".join(notes) +
                            "\n\nLeave every beat that is not affected exactly as it is. The story must still flow, "
                            "as a knowledgeable presenter talking naturally, never bookish. All `say` texts together must be 130 to "
                            f"150 words, each beat at most 14 words.\n\nThe facts must match this:\n{facts}\n\n"
                            "Return the full JSON with the same keys: title, title_roman, description, tags, beats "
                            "(say, see, search).", 0.3)
        notes = _shape_problems(script)
        if notes:
            log(f"    [Writer] draft {round_ + 1}: {'; '.join(notes)}")
            continue
        text = " ".join(b["say"] for b in script["beats"])
        v = gemini.ask_json(
            "You are a strict fact-checker and Hindi script editor. Judge this Hindi YouTube Short against the source.\n"
            f"{facts}\n\nTITLE: {script['title']}\nSCRIPT: {text}\n\n"
            "Return JSON {\"wrong\": [only statements that a viewer would learn wrongly: they contradict the source "
            "or state a specific fact it does not contain. Each one as \"the exact Hindi words -> what the source "
            "says\". Simplifying, rounding, leaving things out, mood words and advice at the end are fine], "
            "\"scores\": {\"hook\": 1-10, \"curiosity\": 1-10, \"natural_hindi\": 1-10, \"value\": 1-10, "
            "\"ending\": 1-10}, \"fixes\": [\"the 1-4 most important concrete improvements\"]}. General mood words "
            "are not facts. Be hard to impress: 8 means you would send it to a friend.", temperature=0.2)
        wrong = [str(w) for w in v.get("wrong") or []]
        sc = {k: float(x) for k, x in (v.get("scores") or {}).items()}
        avg = sum(sc.values()) / max(1, len(sc))
        log(f"    [Checker] draft {round_ + 1}: {avg:.1f}/10, {len(wrong)} wrong fact(s)" +
            "".join(f"\n        {w[:200]}" for w in wrong))
        if not wrong and sc and (best is None or avg > best[0]):
            best = (avg, script)
        if not wrong and avg >= 8 and min(sc.values()) >= 7:
            break
        notes = ["WRONG FACT: " + w for w in wrong]
        if avg < 8:
            notes += [str(f) for f in v.get("fixes") or []]
    if best is None or best[0] < 8:
        raise RuntimeError(f"No draft of {topic['id']} was both true and good enough")
    script = best[1]
    script.update(topic_id=topic["id"], format=topic["kind"], sources=[{k: w[k] for k in ("title", "url")} for w in sources])
    return script


def _transcribe(wav: Path, piece: float = 9.0) -> list[dict]:
    """Word times from Whisper, asked in ~9 s pieces cut at pauses: on long audio it silently skips whole sentences."""
    d, sr = sf.read(wav, dtype="float32")
    hop = sr // 50
    level = np.array([np.sqrt(np.mean(d[k:k + hop] ** 2)) for k in range(0, len(d) - hop, hop)])
    cuts = [0]
    while (len(level) - cuts[-1]) / 50 > piece * 1.5:
        a = cuts[-1] + int((piece - 3) * 50)
        window = np.convolve(level[a:a + 300], np.ones(9) / 9, "same")
        cuts.append(a + 5 + int(np.argmin(window[5:-5])))  # the quietest moment 6-12 s on
    cuts.append(len(d) // hop + 1)
    key = next(k for k in (os.environ.get(n, "").strip().strip('"') for n in ("GROQ_API_KEY_MYTH", "GROQ_API_KEY")) if k)

    def ask(k: int) -> list[dict]:
        buf = io.BytesIO()
        sf.write(buf, d[cuts[k] * hop:cuts[k + 1] * hop], sr, format="WAV")
        for attempt in range(6):  # each model has its own free allowance (100 requests a day)
            model = "whisper-large-v3-turbo" if attempt % 2 else "whisper-large-v3"
            r = requests.post("https://api.groq.com/openai/v1/audio/transcriptions",
                              headers={"Authorization": f"Bearer {key}"}, files={"file": ("a.wav", buf.getvalue())},
                              timeout=60, data={"model": model, "language": "hi", "temperature": "0",
                                                "response_format": "verbose_json", "timestamp_granularities[]": "word"})
            if r.status_code != 429 and r.status_code < 500:
                break
            time.sleep(8 * attempt)
        r.raise_for_status()
        at = cuts[k] * hop / sr
        return [{"word": w["word"], "start": w["start"] + at} for w in r.json().get("words") or []]

    with ThreadPoolExecutor(3) as pool:
        return [w for part in pool.map(ask, range(len(cuts) - 1)) for w in part]


def _letters(text: str) -> str:
    return re.sub(r"[^\w\u0900-\u097f]|[़ँं]", "", text.lower())


def cut_times(beats: list[str], words: list[dict], seconds: float) -> tuple[list[float], float]:
    """When each beat ends (seconds), from the transcript's word times; plus how well the voice matched the script."""
    script = [_letters(b) for b in beats]
    a, heard, owner = "".join(script), "", []
    for w in words:
        t = _letters(w["word"])
        heard += t
        owner += [w] * len(t)
    blocks = difflib.SequenceMatcher(None, a, heard, autojunk=False).get_matching_blocks()
    match = 2 * sum(b.size for b in blocks) / max(1, len(a) + len(heard))
    xs, ys = [0.0], [0.0]
    for b in blocks:
        for k in range(b.size):  # script letter -> the time it is heard (letters share their word's time)
            w = owner[b.b + k]
            first = b.b + k == 0 or owner[b.b + k - 1] is not w
            if first and w["start"] > ys[-1]:
                xs.append(float(b.a + k))
                ys.append(float(w["start"]))
    xs.append(float(len(a)))
    ys.append(max(seconds, ys[-1]))
    ends = np.interp(np.cumsum([len(s) for s in script]), xs, ys)
    ends[-1] = seconds
    return [float(e) for e in ends], match


def record_voice(cfg: dict, script: dict, wav: Path, log=print) -> list[float]:
    """One take of the whole script; a take that doesn't say the words is recorded again. Returns the cut times."""
    v, vid = cfg["voice"], cfg["video"]
    beats = [b["say"] for b in script["beats"]]
    for take in range(3):
        samples, sr = gemini.speak(" ".join(beats), v["voice"], v["style"])
        loud = np.flatnonzero(np.abs(samples) > 0.01)
        samples = samples[max(0, loud[0] - sr // 20):loud[-1] + sr // 5]  # no dead air at either end
        seconds = len(samples) / sr
        sf.write(wav, samples, sr)
        most = vid.get("target_seconds", vid["max_seconds"] - 1)  # a slow take is tightened a little (pitch kept)
        if seconds > most:
            factor = min(1.1, seconds / most)
            if seconds / factor > vid["max_seconds"] - 0.5:
                log(f"    [Voice] take {take + 1} is {seconds:.0f}s: too long")
                continue
            fast = wav.with_name("fast.wav")
            subprocess.run([FFMPEG, "-loglevel", "error", "-y", "-i", str(wav), "-af", f"atempo={factor:.4f}", str(fast)],
                           check=True)
            fast.replace(wav)
            seconds /= factor
        ends, match = cut_times(beats, _transcribe(wav), seconds)
        log(f"    [Voice] take {take + 1}: {seconds:.1f}s, {match:.0%} of the words heard as written")
        if match >= 0.75 and seconds >= vid["min_seconds"]:
            return ends
    raise RuntimeError("The narrator never read the script cleanly")


BAD_TAGS = {"cartoon", "animation", "animated", "3d", "render", "cgi", "illustration", "fantasy", "logo", "intro",
            "background", "motion graphics", "green screen", "chroma key", "ai generated"}


@lru_cache(maxsize=2000)
def _library(**what) -> tuple:
    """Raw Pixabay answers, asked once each; waits when the limit (100 a minute) is reached."""
    for _ in range(4):
        r = _web.get("https://pixabay.com/api/videos/", timeout=30, params={
            "key": os.environ["PIXABAY_API_KEY"].strip().strip('"'), **what})
        if r.status_code != 429:
            break
        time.sleep(20)
    return tuple(r.json().get("hits", [])) if r.ok else ()


def _clip(h: dict) -> dict:
    return {"id": f"px{h['id']}", "url": h["videos"]["large"]["url"], "seconds": h["duration"],
            "tags": ", ".join(h.get("tags", "").split(", ")[:9]),
            "thumb": h["videos"]["small"].get("thumbnail") or h["videos"]["medium"].get("thumbnail")}


def _search(query: str, need: float, used: set[str]) -> list[dict]:
    out = []
    for h in _library(q=query[:90], per_page=50, video_type="film", safesearch="true"):
        big = h["videos"].get("large") or {}
        tags = {t.strip().lower() for t in h.get("tags", "").split(",")}
        if (h.get("isAiGenerated") or tags & BAD_TAGS or f"px{h['id']}" in used or not big.get("url")
                or max(big["width"], big["height"]) < 3840 or h["duration"] < need + 1.5):
            continue
        out.append(_clip(h))
    return out


def _num(x) -> int:
    """The last whole number in a model's answer: 3, "3" and "BEAT 2-3" all mean 3."""
    found = re.findall(r"\d+", str(x))
    return int(found[-1]) if found else 0


_web = requests.Session()  # kept-open connections: many small pictures arrive several times faster
_web.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=8))


def _get(url: str) -> bytes:
    for attempt in range(3):
        try:
            r = _web.get(url, timeout=180)
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            if attempt == 2:
                raise
    return b""


def _sheet(cells: list[tuple[str, Image.Image | None]], columns: int, width: int = 300, height: int = 169) -> bytes:
    rows = -(-len(cells) // columns)
    sheet = Image.new("RGB", (columns * width, rows * (height + 22)))
    draw = ImageDraw.Draw(sheet)
    for i, (label, img) in enumerate(cells):
        x, y = i % columns * width, i // columns * (height + 22)
        if img is not None:
            img = img.copy()
            img.thumbnail((width - 4, height))
            sheet.paste(img, (x, y + 20))
            draw.text((x + 4, y - 1), label, fill="yellow", font_size=20)
    buf = io.BytesIO()
    sheet.save(buf, "JPEG", quality=85)
    return buf.getvalue()


def choose_footage(script: dict, lengths: list[float], used: set[str], log=print) -> list[dict]:
    """Gemini looks at real clips for every beat and picks the one that tells it best (never the same clip twice)."""
    beats, picks = script["beats"], {}
    taken = set(used)
    opening = script.get("opening", 0)  # which of these beats opens the video (None when only fixing later shots)
    story = script.get("story") or " ".join(b["say"] for b in beats)
    for i, b in enumerate(beats):  # clips picked by hand for the written stories
        for pin in b.get("clips") or []:
            hit = next(iter(_library(id=pin.removeprefix("px"))), None)
            if hit and pin not in used and (hit["videos"].get("large") or {}).get("url") and hit["duration"] >= lengths[i] + 0.5:
                c = _clip(hit)
                try:
                    picks[i] = {**c, "img": Image.open(io.BytesIO(_get(c["thumb"]))).convert("RGB"), "score": 10,
                                "hand": True}
                except Exception:
                    continue
                taken.add(pin)
                break
    if picks:
        log(f"    [Footage] {len(picks)}/{len(beats)} shots picked by hand")
    for round_ in range(5):
        todo = [i for i in range(len(beats)) if picks.get(i, {}).get("score", 0) < 7]
        if not todo:
            break

        def options(i: int) -> list[dict]:
            seen, out = set(), []
            found = [_search(q, lengths[i], taken) for q in beats[i]["search"][:4]]
            for rank in range(12):  # interleave the searches: the exact one first
                for hits in found:
                    if rank < len(hits) and hits[rank]["id"] not in seen:
                        seen.add(hits[rank]["id"])
                        out.append(hits[rank])
            out = out[:10]
            for o in out:
                try:
                    o["img"] = Image.open(io.BytesIO(_get(o["thumb"]))).convert("RGB")
                except Exception:
                    o["img"] = None
            out = [o for o in out if o["img"] is not None]
            floor = 45 if i == opening else 12  # mean brightness: near-black clips die on a phone screen
            return [o for o in out if np.asarray(o["img"].convert("L")).mean() >= floor]

        with ThreadPoolExecutor(4) as pool:
            choices = dict(zip(todo, pool.map(options, todo)))
        for at in range(0, len(todo), 4):  # four beats per look
            group = todo[at:at + 4]
            cells = []
            for i in group:
                row = [(f"{i + 1}-{k + 1}", o["img"]) for k, o in enumerate(choices[i])]
                cells += row + [("", None)] * (10 - len(row))
            want = "\n".join(f"BEAT {i + 1}: spoken: {beats[i]['say']} | wanted picture: {beats[i]['see']}\n" + "\n".join(
                f"  {i + 1}-{k + 1} is tagged: {o['tags']}" for k, o in enumerate(choices[i])) for i in group)
            reply = gemini.ask_json(
                f"You are the picture editor of a premium cinematic documentary Short. Full story: {story}\n\n{want}\n\n"
                "The sheet has 10 real clips per beat, labelled beat-option in yellow. For each beat rank its best clips: "
                "it must fit what is said, look beautiful and cinematic, show one clear subject that survives a "
                "vertical crop, and never contradict the story (wrong animal, wrong era, cartoon, text on screen, "
                "funny or cheap look). A person on screen is read as "
                "the person in the story: same gender, about the same age, plausible clothes and place; a man shown for a "
                "girl scores 0, as does a beach for a jungle. The tags tell where and what a clip really is: another city "
                "or country than the story's, or an object from the wrong century, scores 0. When no person fits, prefer hands, feet, shadows or the "
                "place itself. " + (f"Beat {opening + 1} opens the video: only a bright enough, instantly striking picture "
                                    "scores 7. " if opening in group else "") +
                "score 0-10; under 7 means it does not really fit. If nothing scores 7, give "
                "`search`: 3 new 1-3 word stock searches for something different and commonly filmed that would still tell "
                "the line (an object, hands, light, weather, a place).\n"
                "Return JSON {\"beats\": [{\"beat\": 1, \"best\": [{\"option\": 3, \"score\": 8}, ...up to 3], "
                "\"search\": []}]}", images=[_sheet(cells, 10)], temperature=0.2)
            for a in reply.get("beats") or []:
                i = _num(a.get("beat")) - 1
                if i not in group:
                    continue
                for b in a.get("best") or []:
                    k = _num(b.get("option")) - 1
                    if 0 <= k < len(choices[i]) and choices[i][k]["id"] not in taken:
                        if float(b.get("score", 0)) > picks.get(i, {}).get("score", 0):
                            if i in picks:
                                taken.discard(picks[i]["id"])
                            picks[i] = {**choices[i][k], "score": float(b["score"])}
                            taken.add(picks[i]["id"])
                        break
                if a.get("search"):
                    beats[i]["search"] = [str(q) for q in a["search"]][:3]
        log(f"    [Footage] round {round_ + 1}: {sum(p['score'] >= 7 for p in picks.values())}/{len(beats)} shots good")
        if len(picks) == len(beats):
            for i, (search, wrong) in _second_look(beats, picks, story).items():
                if picks[i].get("hand"):
                    continue  # chosen by a person
                log(f"    [Footage] shot {i + 1} rejected ({'wrong' if wrong else 'weak'}), new search: {search}")
                if wrong:
                    taken.add(picks.pop(i)["id"])
                else:
                    picks[i]["score"] = min(picks[i]["score"], 5)  # stays only if nothing better turns up
                beats[i]["search"] = search or beats[i]["search"]
    missing = [i + 1 for i in range(len(beats)) if picks.get(i, {}).get("score", 0) < 5]
    if missing:
        raise RuntimeError(f"No fitting real 4K footage for beat(s) {missing}")
    return [picks[i] for i in range(len(beats))]


def _second_look(beats: list[dict], picks: dict, story: str) -> dict[int, tuple[list[str], bool]]:
    """A strict second opinion on the chosen shots, side by side and larger. Returns {beat: (new searches, contradicts the story)}."""
    order = sorted(picks)
    lines = "\n".join(f"SHOT {i + 1}: spoken: {beats[i]['say']} | wanted: {beats[i]['see']} | clip tags: "
                      f"{picks[i]['tags']}" for i in order)
    reply = gemini.ask_json(
        f"You are the strict director of a premium documentary Short. Full story: {story}\n\n{lines}\n\n"
        "The sheet shows the chosen shot for every line, labelled by number. First describe what each picture really "
        "shows in a few words, then judge it. Reject a shot when a viewer would feel it does not belong: wrong place or "
        "climate (desert, paved road, park, beach or bare winter trees in a jungle story), wrong person (man for a "
        "woman, small children for a teenager, happy people in a tragic line), two shots that look the same, or a "
        "dull, ugly picture. Moody and symbolic shots are fine. `wrong` is true when the shot contradicts the story: "
        "another city or country (read the tags), wrong person, wrong century, wrong animal. Give a rejected shot 3 new "
        "1-3 word stock searches for a different idea that is commonly filmed.\n"
        "Return JSON {\"shots\": [{\"shot\": 1, \"shows\": \"...\", \"ok\": true, \"wrong\": false, "
        "\"search\": []}]}",
        images=[_sheet([(str(i + 1), picks[i]["img"]) for i in order], 4, 480, 270)], temperature=0.1)
    return {_num(s.get("shot")) - 1: ([str(q) for q in s.get("search") or []][:3], bool(s.get("wrong")))
            for s in reply.get("shots") or [] if s.get("ok") is False and _num(s.get("shot")) - 1 in picks}


def _frame(clip: Path, at: float) -> Image.Image:
    raw = subprocess.run([FFMPEG, "-loglevel", "error", "-ss", f"{at:.2f}", "-i", str(clip), "-frames:v", "1", "-vf",
                          "scale=640:-2", "-f", "image2pipe", "-c:v", "png", "-"], capture_output=True, check=True).stdout
    return Image.open(io.BytesIO(raw)).convert("RGB")


SPOTS = (0.16, 0.33, 0.5, 0.67, 0.84)  # where the tall strip can stand in a wide frame


def _peak(clip: Path) -> float:
    """The second at which a clip differs most from its usual look (the lightning flash, the wave breaking)."""
    raw = subprocess.run([FFMPEG, "-loglevel", "error", "-i", str(clip), "-vf", "fps=12,scale=64:36", "-f", "rawvideo",
                          "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, 36, 64).astype(np.float32)
    return float(np.abs(frames - np.median(frames, axis=0)).mean(axis=(1, 2)).argmax()) / 12


def compose(script: dict, clips: list[dict], lengths: list[float], work: Path) -> list[int]:
    """Download the clips and choose moment and vertical crop by looking at the real finished crops.
    Returns the shots that look weak even at their best."""
    beats, opening = script["beats"], script.get("opening", 0)
    story = script.get("story") or " ".join(b["say"] for b in beats)

    def fetch(i: int) -> list[tuple[float, float, Image.Image]]:
        c = clips[i]
        c["file"] = work / f"clip_{i:02d}.mp4"
        if not c["file"].exists() or c.get("have") != c["id"]:
            c["file"].write_bytes(_get(c["url"]))
            c["have"] = c["id"]
        slack = max(0.0, c["seconds"] - lengths[i] - 0.8)
        starts = [0.15 * slack, 0.7 * slack]
        looks = [s + lengths[i] / 2 for s in starts]
        if i == opening:  # open on the most striking instant
            top = _peak(c["file"])
            starts[0] = min(slack, max(0.0, top - 0.5))
            looks[0] = top
        out = []
        for start, look in zip(starts, looks):
            f = _frame(c["file"], look)
            strip = min(f.width, f.height * 9 / 16)
            for x in SPOTS if strip < f.width * 0.9 else (0.5,):
                left = max(0.0, min(f.width - strip, f.width * x - strip / 2))
                out.append((start, x, f.crop((round(left), 0, round(left + strip), f.height))))
        return out

    with ThreadPoolExecutor(4) as pool:
        options = list(pool.map(fetch, range(len(clips))))

    def judge(group: list[int]) -> list[int]:
        cells = []
        for i in group:
            row = [(f"{i + 1}-{k + 1}", o[2]) for k, o in enumerate(options[i])]
            cells += row + [("", None)] * (10 - len(row))
        want = "\n".join(f"SHOT {i + 1}: spoken: {beats[i]['say']} | wanted: {beats[i]['see']}" for i in group)
        reply = gemini.ask_json(
            f"You frame the shots of a premium vertical documentary. Full story: {story}\n\n{want}\n\nEach row of the "
            "sheet is one shot; its cells, labelled shot-option in yellow, are possible vertical framings at different "
            "moments. For each shot pick the framing where the main subject is whole, clearly visible and well placed. "
            "Score that framing 0-10 as a finished shot: under 7 when the thing named in the words is not what fills the "
            "picture (water where a jungle is named), the subject is missing or cut, or the picture is empty, almost black, blurry or boring.\n"
            "Return JSON {\"shots\": [{\"shot\": 1, \"shows\": \"what the chosen cell shows\", \"option\": 3, "
            "\"score\": 8}]}", images=[_sheet(cells, 10, 130, 230)], temperature=0.1)
        weak = []
        for s in reply.get("shots") or []:
            i, k = _num(s.get("shot")) - 1, _num(s.get("option")) - 1
            if i in group and 0 <= k < len(options[i]):
                clips[i]["start"], clips[i]["x"], clips[i]["crop"] = options[i][k]
                if float(s.get("score", 0)) < 7 and not clips[i].get("hand"):  # a person's choice is only reframed
                    weak.append(i)
        return weak + [i for i in group if "crop" not in clips[i] and not clips[i].get("hand")]

    for i, c in enumerate(clips):
        c.pop("crop", None)
        c["start"], c["x"] = options[i][len(options[i]) // 4][:2]  # centre, early
    with ThreadPoolExecutor(2) as pool:
        weak = pool.map(judge, [list(range(n, min(n + 4, len(clips)))) for n in range(0, len(clips), 4)])
        return sorted(i for group in weak for i in group)


def replace_shots(script: dict, clips: list[dict], lengths: list[float], bad: list[int], past: set[str], work: Path,
                  log=print) -> list[int]:
    """Swap the given shots for other clips. Returns those that are still weak."""
    part = {"beats": [script["beats"][i] for i in bad], "opening": bad.index(0) if 0 in bad else None,
            "story": " ".join(b["say"] for b in script["beats"])}
    new = choose_footage(part, [lengths[i] for i in bad], past | {c["id"] for c in clips}, log)
    sub = work / f"again_{len(list(work.glob('again_*')))}"
    sub.mkdir()
    weak = compose(part, new, [lengths[i] for i in bad], sub)
    for i, c in zip(bad, new):
        past.add(clips[i]["id"])
        clips[i] = c
    return [bad[k] for k in weak]


def render_story(cfg: dict, clips: list[dict], ends: list[float], wav: Path, out: Path) -> None:
    """Cut every clip on its words, straight from the 4K source, and lay the voice on top (no music, no text)."""
    v = cfg["video"]
    w, h = v["output_size"]
    fps, total = v["fps"], ends[-1] + 0.4
    marks = [0.0, *ends[:-1], total]

    def shot(i: int) -> None:
        c = clips[i]
        n = round(marks[i + 1] * fps) - round(marks[i] * fps)
        zoom = 1.18 if i in (0, len(clips) - 1) else 1.0  # the hook and the last look come closer
        # crop in one step from the 4K source: strip centred on the subject, kept inside the frame
        crop = (f"crop='min(iw,ih*{w}/{h})/{zoom}':'min(ih,iw*{h}/{w})/{zoom}':"
                f"'max(0,min(iw-ow,iw*{c['x']:.4f}-ow/2))':'(ih-oh)*0.4'")
        vf = (f"fps={fps},{crop},scale={w}:{h}:flags=lanczos,unsharp=5:5:0.6,{v['grade']},"
              "tpad=stop_mode=clone:stop_duration=2,setsar=1,format=yuv420p")
        subprocess.run([FFMPEG, "-loglevel", "error", "-y", "-ss", f"{c['start']:.2f}", "-i", str(c["file"]), "-an",
                        "-frames:v", str(n), "-vf", vf, "-c:v", "libx264", "-preset", v["preset"], "-crf", str(v["crf"]),
                        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                        str(out.with_name(f"shot_{i:02d}.mp4"))], check=True)

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(shot, range(len(clips))))
    joined = out.with_name("shots.txt")
    joined.write_text("".join(f"file 'shot_{i:02d}.mp4'\n" for i in range(len(clips))), encoding="utf-8")
    subprocess.run([FFMPEG, "-loglevel", "error", "-y", "-f", "concat", "-i", str(joined), "-i", str(wav), "-map", "0:v",
                    "-map", "1:a", "-c:v", "copy", "-af", "loudnorm=I=-14:TP=-1.5,apad", "-ar", "48000", "-ac", "2",
                    "-c:a", "aac", "-b:a", "192k", "-t", f"{total:.2f}", "-movflags", "+faststart", str(out)], check=True)


def review(script: dict, video: Path, ends: list[float]) -> list[int]:
    """A last look at the finished video: which shots would embarrass a premium channel?"""
    marks = [0.0, *ends]
    frames = [_frame(video, (a + b) / 2) for a, b in zip(marks, marks[1:])]
    want = "\n".join(f"{i + 1}: {b['say']} | {b['see']}" for i, b in enumerate(script["beats"]))
    reply = gemini.ask_json(
        "These are the finished vertical shots of a premium true-story Short, numbered, with the words spoken over "
        f"them:\n{want}\nList only shots that are clearly broken: subject cut out of frame, wrong subject that "
        "contradicts the words, cartoon, visible text or watermark, almost black. Mood images are fine. "
        "Return JSON {\"bad\": [numbers]}",
        images=[_sheet([(str(i + 1), f) for i, f in enumerate(frames)], 7, 230, 390)], temperature=0.1)
    return [_num(n) - 1 for n in reply.get("bad") or [] if 0 < _num(n) <= len(ends)]


def make_story(cfg: dict, log=print) -> dict:
    """One finished Short, saved in history and ready to upload."""
    from .qc import check
    history = load_history(cfg)
    topic = pick_topic(cfg, history)
    log(f"1/5 Writing a true story: {topic['id']} ({topic['kind']})")
    try:
        script = write_story(cfg, topic, log)
        log(f"    Title: {script['title']}")
        work = resolve(cfg["paths"]["output_dir"]) / f"{datetime.now():%Y%m%d-%H%M%S}-{topic['id']}"
        work.mkdir(parents=True, exist_ok=True)
        (work / "script.json").write_text(json.dumps(script, indent=2, ensure_ascii=False), encoding="utf-8")
        log("2/5 Recording the narrator...")
        ends = record_voice(cfg, script, work / "voice.wav", log)
        lengths = [b - a for a, b in zip([0.0, *ends], ends)]
        lengths[-1] += 0.4
        log("3/5 Choosing real 4K footage...")
        past = {n for h in history for n in h.get("nasa_ids") or []}
        clips = choose_footage(script, lengths, past, log)
        weak = compose(script, clips, lengths, work)
        for _ in range(2):
            if weak:
                log(f"    [Framing] replacing weak shot(s) {[i + 1 for i in weak]}")
                weak = replace_shots(script, clips, lengths, weak, past, work, log)
        log("4/5 Rendering in 4K...")
        video = work / "short.mp4"
        render_story(cfg, clips, ends, work / "voice.wav", video)
        bad = [i for i in review(script, video, ends) if not clips[i].get("hand")]
        if bad:
            log(f"    [Review] replacing shot(s) {[i + 1 for i in bad]}")
            replace_shots(script, clips, lengths, bad, past, work, log)
            render_story(cfg, clips, ends, work / "voice.wav", video)
    except Exception:
        cfg.setdefault("_failed_topics", []).append(topic["id"])  # the retry takes another topic
        raise
    problems = check(cfg, video, ends[-1] + 0.4)
    if problems:
        raise RuntimeError("Quality check failed: " + "; ".join(problems))
    log("    [QC] passed: length, 4K picture, sound, no black or frozen stretches")
    (work / "script.json").write_text(json.dumps(script, indent=2, ensure_ascii=False), encoding="utf-8")
    for f in [*work.glob("shot_*.mp4"), *work.rglob("clip_*.mp4")]:
        f.unlink(missing_ok=True)
    record = {"title": script["title"], "created": datetime.now().isoformat(timespec="seconds"),
              "seconds": round(ends[-1] + 0.4, 1), "file": str(video), "nasa_ids": [c["id"] for c in clips],
              "script": script, "video_id": None, "publish_at": None, "channel": cfg["channel"]["id"]}
    if not cfg.get("_preview"):  # a preview never uses up a topic
        history.append(record)
        save_history(cfg, history)
    log(f"    Saved: {video}")
    return record
