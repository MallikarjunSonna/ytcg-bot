"""Multi-agent script writing with LangGraph.

    Planner -> (novel?) -> Researcher -> Writer -> Fact-Checker -> (approved?) -> done
       ^__________|                        ^   structure |  | accuracy
                                           |_____________|  v
                                                    Fact-Checker <- Editor

- Planner picks a fresh topic and the Wikipedia articles to read.
- Researcher pulls those articles and extracts verifiable facts.
- Writer drafts the Short using ONLY those facts (and redrafts if the structure is wrong).
- Fact-Checker checks every claim against the facts and textbook science.
- Editor fixes only the flagged scenes, so approved scenes are never rewritten.
- Story Editor polishes the approved script once (premise, hook, flow, closing question); the result goes
  back through the Fact-Checker, and the pre-polish version is kept if the polish never passes.
"""
import difflib
import json
import random
import re
from typing import Callable, TypedDict

import yaml
from langgraph.graph import END, StateGraph

from . import prompts_hi, prompts_myth
from .config import resolve
from .llm import chat_json
from .repeats import figures, prompt_note, repeats
from .research import wikipedia


class CriticRejected(RuntimeError):
    """Fact-checked but below the Critic's bar; carries the finished script so the best one can still be used."""

    def __init__(self, script: dict, score: float):
        super().__init__(f"Critic rejected the script (avg {score:.1f}); trying a new topic")
        self.script, self.score = script, score


class State(TypedDict, total=False):
    past_titles: list[str]
    fmt: dict
    rejected: list[str]
    plan: dict
    novel: bool
    topic_attempts: int
    sources: list[dict]
    facts: list[dict]
    script: dict
    feedback: str
    rewrites: int
    approved: bool
    structural: bool
    story_done: bool
    pre_story: dict  # last fact-checked script before the story polish (fallback)
    critic_ok: bool
    critic_rounds: int
    critic_notes: str
    critic_avg: float
    critic_best: float
    used_topics: list[str]  # topic-bank ids already made into videos
    blocked: dict  # subjects/characters covered recently (ytcg/repeats.py): never repeated
    rejected_ids: list[str]
    series: dict  # {"part": 1|2} for two-part stories
    hindi: dict  # the Hindi Adapter's version of the approved English script


PLANNER = """You plan videos for a faceless YouTube Shorts channel.
Concept: {concept}. Audience: {audience}.
Pick ONE fresh, specific, highly clickable topic for a 30-second Short about planets, moons, stars, black holes,
astronauts, spaceflight or physics, told in THIS FORMAT:
  Format: {format_name} - {format_structure}
  Title style example (match the style, not the topic): "{format_title}"
It must be clearly different from every past video and every rejected idea below, in topic AND in title wording
(don't start the title the same way as recent titles).
Pick MASS-APPEAL subjects a 14-year-old already knows (the Sun, Moon, Earth, Mars, Jupiter, Saturn, black holes,
astronauts, the ISS, asteroids, stars, gravity, light) with a surprising angle. Avoid niche or jargon-heavy topics
(plasma physics, isotopes, magnetopause, spectroscopy, orbital mechanics terms).

Past videos:
{past}
Rejected ideas (too similar to past videos):
{rejected}

Return JSON: {{"topic": "short topic name", "title": "max 70 char curiosity title, no hashtags",
"angle": "one sentence on the hook and payoff", "wiki_queries": ["2 or 3 Wikipedia article searches that contain the facts needed"]}}"""

LIVE_RULES = (" REAL-EVENT RULES: everything is real and dated, so use the exact date; never say 'right now',"
              " 'tonight' or 'look up' and never suggest the viewer can see it unless the facts say it is visible to"
              " the naked eye. Plain units (miles, mph, 'closer than the Moon'), no jargon. No doom or fear-mongering:"
              " the real numbers are dramatic enough. Mention once, naturally, where the data comes from (NASA, JPL"
              " or NOAA). End with a specific question about this event, never a filler like 'Ready?'.")

# What the Shorts feed rewards: viewers who don't swipe in the first 2 seconds, watch to the end and replay.
RETENTION_RULES = (" RETENTION RULES: line 1 is at most 10 words and states the single most shocking fact or image of the"
                   " whole video as a plain statement, never a question and never a setup; the viewer must feel 'wait,"
                   " what?' in 2 seconds. No introductions, no context before the payoff, no filler. Every line adds a"
                   " new surprise or raises the stakes. The last line is a short punch that leads straight back into"
                   " line 1, so the video loops seamlessly when it replays.")
TRIAL_RULES = (" TRIAL RULES (35 seconds, viewers have never heard of these people): the accused plus AT MOST two"
               " other named characters, each introduced in a few plain words the first time ('Krishna, the god"
               " who was his cousin'). No extra names, kingdoms or back-story the viewer can't follow in one watch."
               " One charge, one piece of evidence per side, one twist. Line 1 shows the act itself as a vivid image,"
               " then the charge.")

PLANNER_LIVE = """You plan today's Short for a YouTube channel: {concept}. Audience: {audience}.
Every video is about a REAL event from NASA/JPL/NOAA data, so no other channel has made it. Pick ONE candidate
and plan a 40-second Short about it in THIS FORMAT:
  Format: {format_name} - {format_structure}
  Title style example (match the style, not the topic): "{format_title}"

Real events available now (id | name | kind | key numbers):
{candidates}

Choose the event with the strongest real-world hook for a curious 14-year-old: closest, biggest, fastest, most
extreme, or something they can see themselves. Prefer the format's kind of event. The title must be TRUE to the
data (no exaggeration, no "could destroy Earth" unless the data says so), specific (a date, a number) and make
people click. Use dates ("on Dec 10"), never "tonight" or "right now" (the video goes out hours later).
Title in plain words: miles, mph, "closer than the Moon", "the size of a house" (only if the numbers support it);
never jargon like "lunar distances", "AU", "kt", "Kp" or catalogue codes in parentheses.
It must be different from every past video and rejected idea below, in topic AND wording.

Past videos:
{past}
Rejected ideas:
{rejected}

Return JSON: {{"topic_id": "id from the list", "topic": "short topic name", "title": "max 70 char title, no hashtags",
"angle": "one sentence on the hook and payoff"}}"""

RESEARCHER = """You are a research assistant. Topic: {topic}. Angle: {angle}.
From the SOURCE TEXTS below only, extract 10 to 14 short, concrete, surprising facts useful for this Short.
Copy numbers exactly as written. Do not add anything that is not in the texts.

{sources}

Return JSON: {{"facts": [{{"id": 1, "fact": "...", "source": <source number>}}]}}"""

WRITER = """You write narration for a 35-50 second YouTube Short. Audience: {audience}.
Title: {title}
Angle: {angle}
Format: {format_name} - {format_structure}
Follow this format's structure exactly; it's what makes this video feel different from the channel's others.

You may ONLY use these verified facts (cite them by id):
{facts}

Rules:
- 6 to 9 scenes, 100 to 135 words total. Plain, punchy American English; talk to the viewer as "you".
- Scene 1 is a 2-second hook in the style of the format above (not always "what if"): a dramatic image, a bold claim,
  a direct "you" moment or a tease. Never open with a dry statistic.
- BANNED first words (overused AI clichés that make viewers swipe): "Imagine", "Picture this", "Have you ever",
  "Ever wondered", "Did you know", "What if", "In a world", "Let's", "Today". Start mid-action instead, like a movie:
  a striking statement, a sound, a number from the facts, or a direct command ("Look up.", "Stop.", "Right now,").
- Every scene states at least one fact from the list and moves the story forward — stay on the title's
  topic; don't drift into unrelated trivia. No two scenes may say the same thing.
- Only the last scene ends with a question that makes people comment.
- CALLBACK ENDING: the last line echoes the hook's key words with their new meaning (the viewer sees the opening
  differently and rewatches), then a short question for the comments.
- Plain words a 14-year-old understands. No jargon, chemical symbols, isotopes, acronyms or mission trivia.
- Sound confident and vivid. Use "may"/"could"/"might" at most twice in the whole script: set up a hypothetical
  once ("If it happened...") and then describe the textbook consequences with certainty.
- The audience is American: use miles, mph and degrees Fahrenheit (convert metric: 1 km = 0.62 miles, round sensibly,
  e.g. "about 239,000 miles").
- A "what if" scenario is fine, but the consequences you describe must follow from the listed facts.
- Never calculate or estimate new numbers (no scaling, no "X times stronger", no new distances or durations).
  Only use numbers that appear in the facts. Describe hypothetical effects qualitatively ("much stronger tides").
- If the facts show the premise can't really happen, say so early and honestly ("It can't actually happen — but if it
  did...") — that twist is a strong hook.
- No hashtags, emojis or stage directions in narration.
- "search" is 1-3 plain words for cinematic stock VIDEO footage showing this scene (e.g. "earth orbit", "full moon",
  "ocean waves", "volcano eruption", "rocket launch", "galaxy stars", "storm clouds"). Use common visual words that
  footage libraries tag, not proper names of missions or obscure objects.
- "visual" = ONE photorealistic shot for a VFX artist, 15-30 words: the subject, the setting, the camera (wide,
  close-up, from orbit, from the surface), the light. It shows exactly what this scene says. Realistic, like a
  NASA visualisation or a big-budget space film; no people's faces unless the line is about "you", no text.
- "motion" = what MOVES during the shot, 10-20 words: the physical event (planet rotating, debris flying,
  clouds swirling, shockwave expanding, lava flowing) and ONE smooth camera move (slow push-in, orbit, drift).
{feedback}
Return JSON: {{"title": "...", "scenes": [{{"text": "...", "search": "...", "visual": "...", "motion": "...", "fact_ids": [1]}}],
"description": "2-3 sentences", "tags": ["5-10 lowercase tags"]}}"""

CHECKER = """You are a strict science fact-checker for a YouTube Short.
Verified facts:
{facts}

Script:
{script}

Break every scene into its factual claims (skip questions and the clearly hypothetical "what if" premise itself).
Judge each claim. It is OK if it is ANY of:
  (a) stated in the verified facts (unit conversions and rounding are fine),
  (b) standard textbook science any physics teacher would agree with (e.g. "gravity pulls on nearby objects"),
  (c) a hypothetical consequence that follows reasonably from (a) or (b), stated with appropriate hedging, not exaggerated.
It is an ERROR only if it:
  - contains a specific number, date, name or record that is not in the facts,
  - is false or contradicts the facts or textbook science,
  - is sensationalized beyond what physics implies (e.g. "tides bigger than hurricanes", "eclipses lasting hours"),
  - contradicts another scene, or
  - presents a hypothetical as something that really happened or will happen.
Return JSON: {{"claims": [{{"scene": <number>, "claim": "...", "basis": "fact ids, 'textbook' or 'consequence'",
"ok": true or false, "fix": "how to rewrite it, only if not ok"}}]}}
Minor wording or hedging preferences are NOT errors — only flag substantive accuracy problems.
A hook framed with "What if", "Imagine" or "Picture this" is hypothetical by definition — never flag it, and never
ask for disclaimers like "this is hypothetical"."""

EDITOR = """You are the editor of a YouTube Short. The fact-checker flagged problems in some scenes.
Verified facts:
{facts}

Current scenes (numbered from 1):
{scenes}

Problems to fix:
{feedback}

Rewrite ONLY the flagged scenes so they are accurate, keeping the same punchy tone and roughly the same length.
Keep the hook dramatic and keep the "what if" framing; never add disclaimers such as "this is hypothetical".
Do not add any number that is not in the verified facts. Keep American units (miles, °F).
Return JSON: {{"edits": [{{"scene": <number>, "text": "new narration for that scene"}}]}}"""

STORY = """You are the story editor of a viral science YouTube Shorts channel (audience: {audience}).
Title: {title}
Format: {format_name} - {format_structure} (keep this structure; it keeps the channel from feeling repetitive)

Verified facts (the only facts allowed):
{facts}

Fact-checked script (numbered scenes):
{scenes}
{notes}
Make it a story, not a list of trivia. Revise so that:
- Every scene serves the title's exact premise (if the title says "half", the script is about half — no switching premise).
- Scene 1 is a gripping hook in this format's style that makes a viewer stop scrolling.
- BANNED first words (overused AI clichés that make viewers swipe): "Imagine", "Picture this", "Have you ever",
  "Ever wondered", "Did you know", "What if", "In a world", "Let's", "Today". Start mid-action instead, like a movie:
  a striking statement, a sound, a number from the facts, or a direct command ("Look up.", "Stop.", "Right now,").
- Scenes build on each other toward a payoff/twist, with a natural flow ("but", "so", "and then").
- The LAST scene ends with a short question inviting comments.
- CALLBACK ENDING: the last line echoes the hook's key words with their new meaning (the viewer sees the opening
  differently and rewatches), then a short question for the comments.
- 6 to 9 scenes, 100 to 130 words in total; short, spoken sentences.
- Use only the verified facts; add no new numbers or claims. Keep American units.
Return JSON: {{"title": "final title, max 70 characters, no hashtags or emojis",
"scenes": [{{"text": "...", "search": "1-3 plain words for cinematic stock video footage of this scene",
"visual": "keep or adapt the scene's photorealistic shot", "motion": "keep or adapt what moves in it"}}]}}"""

CRITIC = """You are the producer of a top-1% YouTube Shorts science channel. Score this script 1-10 on each,
honestly (7 = good enough to publish, 9-10 = viral-level):
- hook: would a scrolling viewer stop in the first 2 seconds? (cliches, hedging or dry setup = low)
- clarity: would a 14-year-old understand every line? (jargon, symbols, acronyms = low)
- wow: is there a genuinely surprising, share-worthy idea or image?
- flow: does each scene pull into the next like a story (not a list of facts)?
- ending: does it end on a payoff plus a question people want to answer?
Title: {title}
Format: {format_name}
Script:
{scenes}
Channel rules your fixes MUST follow: never suggest opening with "Imagine", "Picture this", "What if", "Did you know",
"Have you ever" or "Ever wondered" (banned cliches); start mid-action instead. No new numbers or facts.
Return JSON: {{"hook": n, "clarity": n, "wow": n, "flow": n, "ending": n,
"notes": "specific, line-level fixes for every score below 8"}}"""

_HASHTAG = re.compile(r"#\w+")
_NUM = r"(\d[\d,]*(?:\.\d+)?)"
_KM_S = re.compile(_NUM + r"\s*(?:km/s|kilomet(?:er|re)s? per second)", re.I)
_KM_H = re.compile(_NUM + r"\s*(?:km/h|kph|kilomet(?:er|re)s? per hour)", re.I)
_KM = re.compile(_NUM + r"\s*(?:km|kilomet(?:er|re)s?)\b", re.I)
_CEL = re.compile(r"(-?\d[\d,]*(?:\.\d+)?)\s*(?:°\s*C\b|degrees? Celsius)", re.I)


def _round3(x: float) -> str:
    """Round to 3 significant figures for narration, e.g. 238,855 -> 239,000; 0.6214 -> 0.621."""
    if x == 0:
        return "0"
    from math import floor, log10
    value = round(x, 2 - int(floor(log10(abs(x)))))
    return f"{value:,.0f}" if abs(value) >= 100 or value == int(value) else f"{value:,}"


def to_us_units(text: str) -> str:
    """Convert metric distances, speeds and temperatures to US units (the audience is American)."""
    def num(m):
        return float(m.group(1).replace(",", ""))
    text = _KM_S.sub(lambda m: f"{_round3(num(m) * 0.621371)} miles per second", text)
    text = _KM_H.sub(lambda m: f"{_round3(num(m) * 0.621371)} miles per hour", text)
    text = _KM.sub(lambda m: f"{_round3(num(m) * 0.621371)} miles", text)
    return _CEL.sub(lambda m: f"{_round3(num(m) * 9 / 5 + 32)} degrees Fahrenheit", text)


def _similar(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio()


def _fmt_facts(facts: list[dict]) -> str:
    return "\n".join(f"[{f['id']}] {f['fact']}" for f in facts)


BANNED_OPENERS = re.compile(
    r"^\W*(imagine|picture (this|it|yourself)|have you ever|ever wonder|did you know|what if|in a world|let'?s|today)\b",
    re.I)


def banned_opener(text: str, cfg: dict | None = None) -> bool:
    pattern = _rules(cfg)["banned_openers"] if cfg else None
    regex = re.compile(pattern, re.I) if pattern else BANNED_OPENERS
    return bool(regex.match(str(text)))


# Per-channel script rules (`script:` in config); these defaults are the original English channel's.
SCRIPT_DEFAULTS = {"prompts": "en", "units": "us", "scenes": [5, 7], "words": [65, 90],
                   "word_slack": [5, 8], "banned_openers": None, "latin_allowed": True}


def _rules(cfg: dict | None) -> dict:
    return {**SCRIPT_DEFAULTS, **((cfg or {}).get("script") or {})}


class _Pack:
    """The prompt set a channel's agents use (`script.prompts`: "en" = this module, "hi" = prompts_hi)."""

    def __init__(self, name: str):
        src = {"hi": prompts_hi, "myth": prompts_myth}.get(name)
        for key in ("PLANNER", "RESEARCHER", "WRITER", "CHECKER", "EDITOR", "STORY", "CRITIC"):
            setattr(self, key, getattr(src, key) if src else globals()[key])
        self.hindi = name == "hi"


_LATIN = re.compile(r"[A-Za-z]{2,}")


def _style_problems(script: dict, cfg: dict | None = None) -> list[str]:
    """Cheap rule checks that don't need an LLM."""
    r = _rules(cfg)
    (s_min, s_max), (w_min, w_max), (lo, hi) = r["scenes"], r["words"], r["word_slack"]
    scenes = script.get("scenes") or []
    if scenes and banned_opener(scenes[0].get("text", ""), cfg):
        problems_open = ["Scene 1 starts with a banned cliché opener (a greeting or 'Imagine / What if / Did you know'"
                         " style line). Rewrite the hook to start mid-scene."]
    else:
        problems_open = []
    words = sum(len(str(s.get("text", "")).split()) for s in scenes)
    problems = problems_open
    if not s_min <= len(scenes) <= s_max:
        problems.append(f"Use {s_min} to {s_max} scenes (you used {len(scenes)}).")
    if not w_min - lo <= words <= w_max + hi:
        problems.append(f"Total narration must be {w_min}-{w_max} words (you used {words}).")
    text = " ".join(str(s.get("text", "")) for s in scenes)
    if _HASHTAG.search(text):
        problems.append("Remove hashtags from narration.")
    if not r["latin_allowed"] and _LATIN.search(text):
        problems.append("Narration must be in Devanagari only; write English words in Devanagari "
                        f"(found: {', '.join(sorted(set(_LATIN.findall(text)))[:5])}).")
    if r.get("english_only") and re.search("[ऀ-ॿ]", text):
        problems.append("Write the narration in English only (no Hindi); a separate adapter makes the Hindi.")
    if not r.get("digits_allowed", True) and re.search(r"\d", text):
        problems.append("Write every number in Hindi words, not digits.")
    texts = [str(s.get("text", "")) for s in scenes]
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            if _similar(texts[i], texts[j]) > 0.6:
                problems.append(f"Scenes {i + 1} and {j + 1} repeat each other; every scene must be different.")
    return problems


def _normalize_scenes(script: dict, cfg: dict | None = None) -> dict:
    us = _rules(cfg)["units"] == "us"
    for s in script.get("scenes", []):
        text = _clean(s.get("text", ""))
        s["text"] = to_us_units(text) if us else text
    return script


_LIVE = None  # live seeds are fetched once per run


def load_topics(cfg: dict) -> list[dict]:
    """The channel's curated topic bank (`channel.topic_bank`), each with verified Wikipedia sources."""
    if cfg["channel"].get("topic_source") == "live":  # real events from NASA/JPL/NOAA (ytcg/skynews.py)
        global _LIVE
        if _LIVE is None:
            from .skynews import seeds
            _LIVE = seeds()
        return _LIVE
    path = cfg["channel"].get("topic_bank")
    if not path or not resolve(path).exists():
        return []
    with open(resolve(path), encoding="utf-8") as f:
        return [t for t in (yaml.safe_load(f) or {}).get("topics", []) if t.get("id") and t.get("wiki")]


def _candidates(topics: list[dict], used_ids: set[str], fmt: dict, k: int = 12,
                banned_characters: set[str] | None = None) -> list[dict]:
    """Unused topics, the format's favourite categories first (a countdown needs places, a case file needs a case).
    A topic whose main character had a video recently is never offered (no Karna two days after Karna)."""
    fresh = [t for t in topics if t["id"] not in used_ids
             and not (figures(t) & (banned_characters or set()))]
    random.shuffle(fresh)
    liked = set(fmt.get("categories") or [])
    fresh.sort(key=lambda t: t.get("category") not in liked)
    return fresh[:k]


def build_graph(cfg: dict, log: Callable[[str], None]):
    ch, ag = cfg["channel"], cfg["agents"]
    rules = _rules(cfg)
    P = _Pack(rules["prompts"])
    topics = load_topics(cfg)
    extra = {}  # Hindi-only template fields (str.format ignores unused keys, so English prompts are unaffected)
    write_cfg = cfg  # rules for the drafts the Writer/Editor/Story Editor produce
    if P.hindi:
        # The writers' room works in English; only the Adapter's output has to meet the Hindi rules.
        words_en = rules.get("words_en", [60, 80])
        extra = {"story_guide": prompts_hi.STORY_GUIDE, "banned": prompts_hi.BANNED_EN,
                 "scenes_min": rules["scenes"][0], "scenes_max": rules["scenes"][1],
                 "words_min": words_en[0], "words_max": words_en[1]}
        write_cfg = {**cfg, "script": {**(cfg.get("script") or {}), "words": words_en, "word_slack": [5, 8],
                                       "latin_allowed": True, "banned_openers": None, "prompts": "en",
                                       "english_only": True}}

    def ending(state: State) -> str:
        part = (state.get("series") or {}).get("part")
        return {1: prompts_hi.ENDING_PART1, 2: prompts_hi.ENDING_PART2}.get(part, prompts_hi.ENDING_STANDALONE)

    def planner(state: State) -> State:
        attempts = state.get("topic_attempts", 0) + 1
        past = state.get("past_titles", [])
        blocked = state.get("blocked") or {}
        f = state["fmt"]
        common = dict(concept=f.get("concept") or ch["concept"], audience=ch["audience"], format_name=f["name"],
                      format_structure=f["structure"], format_title=f["title_style"],
                      past=("\n".join(f"- {t}" for t in past[-80:]) or "- (none)")
                      + prompt_note(blocked)
                      + (f"\n\n{cfg['_insights']}" if cfg.get("_insights") else ""),
                      rejected="\n".join(f"- {t}" for t in state.get("rejected", [])) or "- (none)")
        # an "evergreen" format on a live-events channel plans freely (proven science formats, no event feed)
        cands = [] if (f.get("evergreen") and ch.get("topic_source") == "live") else _candidates(
            topics, set(state.get("used_topics", [])) | set(state.get("rejected_ids", [])), f,
            banned_characters=set(blocked.get("characters") or ()))
        if cands:
            listing = "\n".join(f"- id={t['id']} | {t['name']}" + (f" ({t['hindi']})" if t.get("hindi") else "")
                                + f" | {t.get('category')} | {t.get('hook', '')}" for t in cands)
            template = PLANNER_LIVE if ch.get("topic_source") == "live" else P.PLANNER
            plan = chat_json(cfg, "Reply with JSON only.", template.format(candidates=listing, **common),
                             temperature=0.9, role="planner")
            topic = next((t for t in cands if t["id"] == plan.get("topic_id")), None) or cands[0]
            plan["topic_id"], plan["wiki_queries"] = topic["id"], topic["wiki"]
            if topic.get("source", {}).get("text"):
                plan["seed"] = topic["source"]  # the real event's data: the first source the facts come from
            plan["keyword"] = topic["name"]  # English name for the "| Bhangarh Fort" title suffix (search)
            plan["hindi_name"] = topic.get("hindi", "")
            plan.setdefault("topic", topic["name"])
        else:
            template = prompts_hi.PLANNER_FREE if P.hindi else P.PLANNER
            plan = chat_json(cfg, "Reply with JSON only.", template.format(**common),
                             temperature=1.0, role="planner")
        closest = max((_similar(plan.get("title", ""), t) for t in past), default=0.0)
        dup = repeats(plan.get("title", ""), blocked)
        novel = bool(plan.get("title")) and bool(plan.get("wiki_queries")) and closest < 0.6 and not dup
        log(f"    [Planner] {plan.get('title')}" + ("" if novel else
            f"  (repeats {', '.join(sorted(dup))}, retrying)" if dup else "  (too similar, retrying)"))
        rejected = state.get("rejected", []) + ([] if novel else [plan.get("title", "")])
        rejected_ids = state.get("rejected_ids", []) + ([] if novel else [plan.get("topic_id", "")])
        return {"plan": plan, "novel": novel, "topic_attempts": attempts, "rejected": rejected,
                "rejected_ids": rejected_ids}

    def researcher(state: State) -> State:
        plan = state["plan"]
        sources = [dict(plan["seed"])] if plan.get("seed") else []
        for q in plan["wiki_queries"][:3]:
            try:
                page = wikipedia(q, max_chars=cfg.get("research", {}).get("max_chars", 3500))
            except Exception as e:
                log(f"    [Researcher] Wikipedia lookup failed for '{q}': {e}")
                continue
            if page and page["url"] not in {s["url"] for s in sources}:
                sources.append(page)
        if not sources:
            raise RuntimeError("Researcher found no sources")
        text = "\n\n".join(f"SOURCE {i + 1}: {s['title']}\n{s['text']}" for i, s in enumerate(sources))
        facts = chat_json(cfg, "Reply with JSON only.", P.RESEARCHER.format(
            topic=plan["topic"], angle=plan.get("angle", ""), sources=text),
            temperature=0.2, role="researcher").get("facts", [])
        facts = [f for f in facts if str(f.get("fact", "")).strip()]
        log(f"    [Researcher] {len(facts)} facts from: " + ", ".join(s["title"] for s in sources))
        return {"sources": sources, "facts": facts}

    def writer(state: State) -> State:
        plan = state["plan"]
        redraft = "script" in state  # sent back for a structural problem (scene count / length)
        fb = state.get("feedback", "") if redraft else ""
        if fb and state.get("structural"):  # show the draft with counts so it is trimmed/extended, not restarted
            prev = state["script"].get("scenes") or []
            if prev:
                total = sum(len(str(s.get("text", "")).split()) for s in prev)
                fb += ("\nYour previous draft (keep its story, scenes and shots; only cut or add words to fix the "
                       f"problems above; total now {total} words):\n" + "\n".join(
                           f"{i + 1}. ({len(str(s.get('text', '')).split())} words) {s.get('text', '')}"
                           for i, s in enumerate(prev)))
        script = chat_json(cfg, "Reply with JSON only.", P.WRITER.format(**extra, ending=ending(state),
            audience=ch["audience"], title=plan["title"], angle=plan.get("angle", ""),
            format_name=state["fmt"]["name"], format_structure=state["fmt"]["structure"],
            facts=_fmt_facts(state["facts"]),
            feedback=f"\nYour previous draft was rejected. Fix these problems:\n{fb}\n" if fb else "",
        ), role="writer")
        n = state.get("rewrites", 0) + (1 if redraft else 0)
        log(f"    [Writer] {'redraft' if redraft else 'draft'}: {len(script.get('scenes', []))} scenes")
        return {"script": _normalize_scenes(script, write_cfg), "rewrites": n}

    def editor(state: State) -> State:
        script = state["script"]
        scenes = script.get("scenes", [])
        numbered = "\n".join(f"{i + 1}. {s.get('text')}" for i, s in enumerate(scenes))
        edits = chat_json(cfg, "Reply with JSON only.", P.EDITOR.format(
            facts=_fmt_facts(state["facts"]), scenes=numbered, feedback=state.get("feedback", ""),
        ), temperature=0.4, role="editor").get("edits", [])
        changed = 0
        for e in edits:
            try:
                idx = int(e.get("scene")) - 1
            except (TypeError, ValueError):
                continue
            if 0 <= idx < len(scenes) and str(e.get("text", "")).strip():
                scenes[idx]["text"] = e["text"]
                changed += 1
        n = state.get("rewrites", 0) + 1
        log(f"    [Editor] round {n}: fixed {changed} scene(s)")
        return {"script": _normalize_scenes(script, write_cfg), "rewrites": n}

    def story(state: State) -> State:
        script = state["script"]
        numbered = "\n".join(f"{i + 1}. {s.get('text')}" for i, s in enumerate(script.get("scenes", [])))
        notes = (f"\nThe channel's producer rejected the last version. Fix ALL of these:\n{state['critic_notes']}\n"
                 if state.get("critic_notes") else "")
        revised, problems = None, []
        for _ in range(2):  # one retry with the exact structure problems, so the Critic's notes aren't lost
            try:
                revised = chat_json(cfg, "Reply with JSON only.", P.STORY.format(**extra, ending=ending(state),
                    audience=ch["audience"], title=script.get("title") or state["plan"]["title"],
                    format_name=state["fmt"]["name"], format_structure=state["fmt"]["structure"],
                    facts=_fmt_facts(state["facts"]), scenes=numbered,
                    notes=notes + ("\nYour last revision broke these rules, fix them too:\n"
                                   + "\n".join(f"- {p}" for p in problems) if problems else ""),
                ), temperature=0.7, role="story")
            except RuntimeError as e:
                log(f"    [Story Editor] skipped ({e})")
                return {"story_done": True}
            problems = _style_problems(revised, write_cfg)
            if not problems:
                break
        if problems:  # keep the approved script if the polish still breaks structure
            log(f"    [Story Editor] revision rejected ({'; '.join(problems)[:150]}); keeping approved script")
            return {"story_done": True}
        old = script.get("scenes", [])
        scenes = [{**{k: old[i][k] for k in ("visual", "motion") if i < len(old) and old[i].get(k)},
                   **{k: v for k, v in s.items() if v}}
                  for i, s in enumerate(revised["scenes"])]  # a missing shot keeps the approved one
        merged = {**script, "scenes": scenes,"title": revised.get("title") or script.get("title"),
                  "title_roman": revised.get("title_roman") or script.get("title_roman")}
        log(f"    [Story Editor] polished: {len(merged['scenes'])} scenes -> back to Fact-Checker")
        return {"script": _normalize_scenes(merged, write_cfg), "story_done": True, "approved": False,
                "pre_story": script}

    def checker(state: State) -> State:
        script = state["script"]
        problems = _style_problems(script, write_cfg)
        if problems:  # structural: the Writer must redraft; skip the LLM check to save tokens
            log(f"    [Fact-Checker] structure issue(s), back to Writer: {'; '.join(problems)}")
            return {"approved": False, "structural": True, "feedback": "\n".join(f"- {p}" for p in problems)}
        verdict = chat_json(cfg, "Reply with JSON only.", P.CHECKER.format(
            facts=_fmt_facts(state["facts"]),
            script=json.dumps({"scenes": [s.get("text") for s in script.get("scenes", [])]}, indent=1, ensure_ascii=False),
        ), temperature=0.1, role="checker")
        claims = verdict.get("claims") or []
        if not claims:
            problems.append("Fact-checker returned no claims; rewrite more clearly.")
        for c in claims:
            if c.get("ok") is not True:
                problems.append(f"Scene {c.get('scene')}: \"{c.get('claim')}\" is not accurate. Fix: {c.get('fix')}")
        approved = not problems
        log("    [Fact-Checker] approved" if approved else f"    [Fact-Checker] {len(problems)} issue(s), sending back")
        for p in problems:
            log(f"        - {p}")
        return {"approved": approved, "structural": False, "feedback": "\n".join(f"- {p}" for p in problems)}

    def adapter(state: State) -> State:
        """Hindi Adapter: re-creates the approved English story as spoken Hindi (same scenes, same facts)."""
        script, plan = state["script"], state["plan"]
        scenes = script.get("scenes", [])
        numbered = "\n".join(f"{i + 1}. {s.get('text')}" for i, s in enumerate(scenes))
        notes = (f"\nThe producer rejected the last Hindi version. Fix ALL of these:\n{state['critic_notes']}\n"
                 if state.get("critic_notes") else "")
        best, problems = None, []
        for _ in range(3):
            try:
                out = chat_json(cfg, "Reply with JSON only.", prompts_hi.ADAPTER.format(
                    topic=plan.get("topic", ""), hindi_name=plan.get("hindi_name") or plan.get("topic", ""),
                    title=script.get("title") or plan.get("title", ""), scenes=numbered, notes=notes,
                    n_scenes=len(scenes),
                    feedback=("\nYour last version broke these rules, fix them:\n" + "\n".join(f"- {p}" for p in problems)
                              if problems else "")), temperature=0.6, role="adapter")
            except RuntimeError as e:
                log(f"    [Hindi Adapter] failed ({e})")
                break
            hindi_scenes = [{"text": str(t.get("text", t) if isinstance(t, dict) else t)}
                            for t in out.get("scenes") or []]
            cand = {**out, "scenes": hindi_scenes}
            problems = _style_problems(cand, cfg)
            if len(hindi_scenes) != len(scenes):
                problems.append(f"Write exactly {len(scenes)} scenes (you wrote {len(hindi_scenes)}).")
            if best is None or len(problems) < best[1]:
                best = (cand, len(problems))
            if not problems:
                break
        if best is None:
            raise RuntimeError("Hindi Adapter produced nothing")
        hindi = _normalize_scenes(best[0], cfg)
        words = sum(len(s["text"].split()) for s in hindi["scenes"])
        log(f"    [Hindi Adapter] {len(hindi['scenes'])} scenes, {words} words"
            + (f" (still: {'; '.join(problems)[:120]})" if problems else ""))
        return {"hindi": hindi}

    def critic(state: State) -> State:
        script = state.get("hindi") or state["script"]
        numbered = "\n".join(f"{i + 1}. {s.get('text')}" for i, s in enumerate(script.get("scenes", [])))
        try:
            r = chat_json(cfg, "Reply with JSON only.", P.CRITIC.format(
                title=script.get("title") or state["plan"]["title"], format_name=state["fmt"]["name"],
                scenes=numbered), temperature=0.2, role="checker")
        except RuntimeError as e:
            log(f"    [Critic] unavailable ({e}); not passing unreviewed script")
            return {"critic_ok": False, "critic_rounds": 99, "critic_notes": "", "critic_avg": 0.0}
        keys = ("hook", "clarity", "wow", "flow", "ending")
        scores = {k: int(r.get(k, 0) or 0) for k in keys}
        avg = sum(scores.values()) / len(keys)
        ok = avg >= ag.get("critic_min_avg", 7) and min(scores.values()) >= ag.get("critic_min_score", 6)
        n = state.get("critic_rounds", 0) + 1
        log(f"    [Critic] " + " ".join(f"{k}={v}" for k, v in scores.items())
            + ("  -> approved" if ok else f"  -> rewrite ({r.get('notes', '')[:160]})"))
        best = max(state.get("critic_best", 0.0), avg)
        return {"critic_ok": ok, "critic_rounds": n, "critic_notes": str(r.get("notes", "")),
                "critic_avg": avg, "critic_best": best}

    g = StateGraph(State)
    g.add_node("planner", planner)
    g.add_node("researcher", researcher)
    g.add_node("writer", writer)
    g.add_node("checker", checker)
    g.add_node("editor", editor)
    # Part 2 of a two-part story already has its plan and facts: start straight at the Writer.
    g.set_conditional_entry_point(lambda s: "writer" if s.get("facts") else "planner")
    g.add_conditional_edges("planner", lambda s: "researcher" if s["novel"] or
                            s["topic_attempts"] >= ag["max_topic_retries"] else "planner")
    g.add_edge("researcher", "writer")
    g.add_edge("writer", "checker")
    g.add_node("story", story)

    if P.hindi:
        g.add_node("adapter", adapter)
        g.add_edge("adapter", "critic")
    reviewer = "adapter" if P.hindi else "critic"

    def after_check(s: State) -> str:
        if s["approved"]:
            return reviewer if s.get("story_done") else "story"
        if s["rewrites"] >= ag["max_rewrites"]:
            # A polish broke a script the Fact-Checker had already approved: ship that one instead of failing.
            return "revert" if s.get("pre_story") else END
        return "writer" if s.get("structural") else "editor"

    def revert(state: State) -> State:
        """Fall back to the last fact-checked script when the Story Editor/Critic polish can't be re-approved."""
        log("    [Fact-Checker] polish not re-approved in time; using the last approved script")
        return {"script": state["pre_story"], "approved": True, "story_done": True, "feedback": "",
                # the Critic still reviews it once (and the Hindi Adapter runs), but can't send it back again
                "critic_rounds": max(state.get("critic_rounds", 0), ag.get("critic_rounds", 2))}

    g.add_node("revert", revert)
    g.add_edge("revert", reviewer)

    g.add_conditional_edges("checker", after_check)
    g.add_node("critic", critic)
    g.add_conditional_edges("critic", lambda s: END if s["critic_ok"] or
                            s["critic_rounds"] >= ag.get("critic_rounds", 2) else "story")
    g.add_edge("story", "checker")
    g.add_edge("editor", "checker")
    return g.compile()


def _clean(text) -> str:
    text = _HASHTAG.sub("", str(text)).replace(" ", " ").replace("‑", "-")
    return re.sub(r"\s{2,}", " ", text).strip(" -–—")


def pick_format(cfg: dict, recent_formats: list[str]) -> dict:
    """Least-recently-used format (so every format is used before any repeats), never the previous one."""
    formats = cfg["channel"]["formats"]
    last_used = {f["name"]: -1 for f in formats}
    for i, name in enumerate(recent_formats):
        if name in last_used:
            last_used[name] = i
    weights = cfg.get("_format_weights") or {}
    if weights:  # learned from the channel's stats: better formats come up more often, all keep rotating
        recent = set(recent_formats[-2:])
        pool = [f for f in formats if f["name"] not in recent] or formats
        return random.choices(pool, weights=[weights.get(f["name"], 1.0) for f in pool])[0]
    oldest = min(last_used.values())
    return random.choice([f for f in formats if last_used[f["name"]] == oldest])


def write_script(cfg: dict, past_titles: list[str], log: Callable[[str], None] = print,
                 recent_formats: list[str] | None = None, used_topics: list[str] | None = None,
                 pending: dict | None = None, blocked: dict | None = None) -> dict:
    """Write one fact-checked, Critic-approved script.

    `pending` = the script of a part 1 whose part 2 isn't made yet: this run writes that part 2 from the same
    plan and facts (viewers who saw the cliffhanger come back for it).
    """
    graph = build_graph(cfg, log)
    if pending:
        ser = pending["series"]
        fmt = next((f for f in cfg["channel"]["formats"] if f["name"] == pending.get("format")),
                   {"name": pending.get("format", "two_part"), "structure": "", "title_style": ""})
        log(f"    [Format] {fmt['name']} (part 2 of: {pending['title']})")
        plan = {**ser["plan"], "title": ser["plan"].get("title", pending["title"])}
        state = {"past_titles": past_titles, "fmt": fmt, "plan": plan, "facts": ser["facts"],
                 "sources": pending.get("sources", []), "series": {"part": 2}}
    else:
        fmt = pick_format(cfg, recent_formats or [])
        fmt = {**fmt, "structure": fmt["structure"] + RETENTION_RULES}
        if cfg["channel"].get("topic_source") == "live" and not fmt.get("evergreen"):
            fmt = {**fmt, "structure": fmt["structure"] + LIVE_RULES}
        elif fmt.get("trial"):
            fmt = {**fmt, "structure": fmt["structure"] + TRIAL_RULES}
        log(f"    [Format] {fmt['name']}")
        state = {"past_titles": past_titles, "fmt": fmt, "used_topics": used_topics or [], "blocked": blocked or {}}
        if fmt.get("series"):
            state["series"] = {"part": 1}
    final = graph.invoke(state, {"recursion_limit": 60})
    if not final.get("approved"):
        raise RuntimeError("Fact-checker did not approve the script:\n" + final.get("feedback", ""))
    script = final["script"]
    dup = repeats(script.get("title", ""), blocked or {})
    if dup and not pending:
        raise RuntimeError(f"Repeated subject ({', '.join(sorted(dup))}): not making the same video again")
    plan = final["plan"]
    if final.get("hindi"):  # viewers get the Hindi; the fact-checked English stays alongside for reference
        hi = final["hindi"]
        en_scenes = script.get("scenes", [])
        script = {**script, "title": hi.get("title") or plan.get("title"), "title_roman": hi.get("title_roman"),
                  "description": hi.get("description", ""), "tags": hi.get("tags", []),
                  "scenes": [{"text": h["text"], "text_en": e.get("text", ""), "search": e.get("search", "")}
                             for h, e in zip(hi["scenes"], en_scenes)]}
    script["title"] = _clean(script.get("title") or plan["title"])[:90]
    script["title_roman"] = _clean(script.get("title_roman") or plan.get("title_roman", ""))[:90]
    script["description"] = _clean(script.get("description", ""))
    fallback = cfg["channel"].get("fallback_search", "space")
    script["scenes"] = [{"text": _clean(s["text"]), "search": _clean(s.get("search", "")) or fallback,
                         **({"text_en": s["text_en"]} if s.get("text_en") else {}),
                         **({"visual": _clean(s["visual"])} if s.get("visual") else {}),
                         **({"motion": _clean(s["motion"])} if s.get("motion") else {})}
                        for s in script["scenes"] if _clean(s.get("text", ""))]
    script["tags"] = [_clean(t).lower() for t in script.get("tags", []) if _clean(t)][:15]
    script["sources"] = [{"title": s["title"], "url": s["url"]} for s in final.get("sources", [])]
    script["format"] = fmt["name"]
    script["topic_id"] = plan.get("topic_id") or (pending or {}).get("topic_id")
    part = (final.get("series") or {}).get("part")
    suffix = []
    if cfg["channel"].get("title_keyword") and (plan.get("keyword") or plan.get("topic")):
        kw = re.sub(r"\s*\(.*?\)", "", plan.get("keyword") or plan["topic"]).strip()
        if kw.lower() not in script["title"].lower():
            suffix.append(kw)
    if part:
        labels = cfg["channel"].get("part_labels", ["Part 1", "Part 2"])
        script["title"] = re.sub(r"\s*[|:-]?\s*(" + "|".join(map(re.escape, labels)) + r")\s*$", "",
                                 script["title"])
        suffix.append(labels[part - 1])
    if suffix:
        base = script["title"].split(" | ")[0].strip()
        script["title"] = " | ".join([base, *suffix])[:90]
    if part:
        if part == 1:
            script["series"] = {"part": 1, "plan": plan, "facts": final["facts"]}
        else:
            script["series"] = {"part": 2, "part1_title": pending["title"], "part1_video_id": pending.get("video_id")}
    script["critic_avg"] = round(final.get("critic_avg", 0.0), 1)
    if not final.get("critic_ok"):
        raise CriticRejected(script, final.get("critic_avg", 0.0))
    return script
