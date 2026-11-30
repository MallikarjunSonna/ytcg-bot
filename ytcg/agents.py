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

from langgraph.graph import END, StateGraph

from .llm import chat_json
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


PLANNER = """You plan videos for a faceless YouTube Shorts channel.
Concept: {concept}. Audience: {audience}.
Pick ONE fresh, specific, highly clickable topic for a 40-second Short about planets, moons, stars, black holes,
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
{feedback}
Return JSON: {{"title": "...", "scenes": [{{"text": "...", "search": "...", "fact_ids": [1]}}],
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
- 6 to 9 scenes, 100 to 130 words in total; short, spoken sentences.
- Use only the verified facts; add no new numbers or claims. Keep American units.
Return JSON: {{"title": "final title, max 70 characters, no hashtags or emojis",
"scenes": [{{"text": "...", "search": "1-3 plain words for cinematic stock video footage of this scene"}}]}}"""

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


def banned_opener(text: str) -> bool:
    return bool(BANNED_OPENERS.match(str(text)))


def _style_problems(script: dict) -> list[str]:
    """Cheap rule checks that don't need an LLM."""
    scenes = script.get("scenes") or []
    if scenes and banned_opener(scenes[0].get("text", "")):
        problems_open = ["Scene 1 starts with a banned cliché opener (Imagine / Picture this / What if / Did you know"
                         " / Have you ever...). Rewrite the hook to start mid-action."]
    else:
        problems_open = []
    words = sum(len(str(s.get("text", "")).split()) for s in scenes)
    problems = problems_open
    if not 6 <= len(scenes) <= 9:
        problems.append(f"Use 6 to 9 scenes (you used {len(scenes)}).")
    if not 95 <= words <= 145:
        problems.append(f"Total narration must be 100-135 words (you used {words}).")
    text = " ".join(str(s.get("text", "")) for s in scenes)
    if _HASHTAG.search(text):
        problems.append("Remove hashtags from narration.")
    texts = [str(s.get("text", "")) for s in scenes]
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            if _similar(texts[i], texts[j]) > 0.6:
                problems.append(f"Scenes {i + 1} and {j + 1} repeat each other; every scene must be different.")
    return problems


def _normalize_scenes(script: dict) -> dict:
    for s in script.get("scenes", []):
        s["text"] = to_us_units(_clean(s.get("text", "")))
    return script


def build_graph(cfg: dict, log: Callable[[str], None]):
    ch, ag = cfg["channel"], cfg["agents"]

    def planner(state: State) -> State:
        attempts = state.get("topic_attempts", 0) + 1
        past = state.get("past_titles", [])
        f = state["fmt"]
        plan = chat_json(cfg, "Reply with JSON only.", PLANNER.format(
            concept=ch["concept"], audience=ch["audience"], format_name=f["name"],
            format_structure=f["structure"], format_title=f["title_style"],
            past="\n".join(f"- {t}" for t in past[-80:]) or "- (none)",
            rejected="\n".join(f"- {t}" for t in state.get("rejected", [])) or "- (none)",
        ), temperature=1.0, role="planner")
        closest = max((_similar(plan.get("title", ""), t) for t in past), default=0.0)
        novel = bool(plan.get("title")) and plan.get("wiki_queries") and closest < 0.6
        log(f"    [Planner] {plan.get('title')}" + ("" if novel else "  (too similar, retrying)"))
        rejected = state.get("rejected", []) + ([] if novel else [plan.get("title", "")])
        return {"plan": plan, "novel": novel, "topic_attempts": attempts, "rejected": rejected}

    def researcher(state: State) -> State:
        plan = state["plan"]
        sources = []
        for q in plan["wiki_queries"][:3]:
            try:
                page = wikipedia(q)
            except Exception as e:
                log(f"    [Researcher] Wikipedia lookup failed for '{q}': {e}")
                continue
            if page and page["url"] not in {s["url"] for s in sources}:
                sources.append(page)
        if not sources:
            raise RuntimeError("Researcher found no sources")
        text = "\n\n".join(f"SOURCE {i + 1}: {s['title']}\n{s['text']}" for i, s in enumerate(sources))
        facts = chat_json(cfg, "Reply with JSON only.", RESEARCHER.format(
            topic=plan["topic"], angle=plan.get("angle", ""), sources=text),
            temperature=0.2, role="researcher").get("facts", [])
        facts = [f for f in facts if str(f.get("fact", "")).strip()]
        log(f"    [Researcher] {len(facts)} facts from: " + ", ".join(s["title"] for s in sources))
        return {"sources": sources, "facts": facts}

    def writer(state: State) -> State:
        plan = state["plan"]
        redraft = "script" in state  # sent back for a structural problem (scene count / length)
        fb = state.get("feedback", "") if redraft else ""
        script = chat_json(cfg, "Reply with JSON only.", WRITER.format(
            audience=ch["audience"], title=plan["title"], angle=plan.get("angle", ""),
            format_name=state["fmt"]["name"], format_structure=state["fmt"]["structure"],
            facts=_fmt_facts(state["facts"]),
            feedback=f"\nYour previous draft was rejected. Fix these problems:\n{fb}\n" if fb else "",
        ), role="writer")
        n = state.get("rewrites", 0) + (1 if redraft else 0)
        log(f"    [Writer] {'redraft' if redraft else 'draft'}: {len(script.get('scenes', []))} scenes")
        return {"script": _normalize_scenes(script), "rewrites": n}

    def editor(state: State) -> State:
        script = state["script"]
        scenes = script.get("scenes", [])
        numbered = "\n".join(f"{i + 1}. {s.get('text')}" for i, s in enumerate(scenes))
        edits = chat_json(cfg, "Reply with JSON only.", EDITOR.format(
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
        return {"script": _normalize_scenes(script), "rewrites": n}

    def story(state: State) -> State:
        script = state["script"]
        numbered = "\n".join(f"{i + 1}. {s.get('text')}" for i, s in enumerate(script.get("scenes", [])))
        notes = (f"\nThe channel's producer rejected the last version. Fix ALL of these:\n{state['critic_notes']}\n"
                 if state.get("critic_notes") else "")
        revised, problems = None, []
        for _ in range(2):  # one retry with the exact structure problems, so the Critic's notes aren't lost
            try:
                revised = chat_json(cfg, "Reply with JSON only.", STORY.format(
                    audience=ch["audience"], title=script.get("title") or state["plan"]["title"],
                    format_name=state["fmt"]["name"], format_structure=state["fmt"]["structure"],
                    facts=_fmt_facts(state["facts"]), scenes=numbered,
                    notes=notes + ("\nYour last revision broke these rules, fix them too:\n"
                                   + "\n".join(f"- {p}" for p in problems) if problems else ""),
                ), temperature=0.7, role="story")
            except RuntimeError as e:
                log(f"    [Story Editor] skipped ({e})")
                return {"story_done": True}
            problems = _style_problems(revised)
            if not problems:
                break
        if problems:  # keep the approved script if the polish still breaks structure
            log(f"    [Story Editor] revision rejected ({'; '.join(problems)[:150]}); keeping approved script")
            return {"story_done": True}
        merged = {**script, "scenes": revised["scenes"], "title": revised.get("title") or script.get("title")}
        log(f"    [Story Editor] polished: {len(merged['scenes'])} scenes -> back to Fact-Checker")
        return {"script": _normalize_scenes(merged), "story_done": True, "approved": False,
                "pre_story": script}

    def checker(state: State) -> State:
        script = state["script"]
        problems = _style_problems(script)
        if problems:  # structural: the Writer must redraft; skip the LLM check to save tokens
            log(f"    [Fact-Checker] structure issue(s), back to Writer: {'; '.join(problems)}")
            return {"approved": False, "structural": True, "feedback": "\n".join(f"- {p}" for p in problems)}
        verdict = chat_json(cfg, "Reply with JSON only.", CHECKER.format(
            facts=_fmt_facts(state["facts"]),
            script=json.dumps({"scenes": [s.get("text") for s in script.get("scenes", [])]}, indent=1),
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

    def critic(state: State) -> State:
        script = state["script"]
        numbered = "\n".join(f"{i + 1}. {s.get('text')}" for i, s in enumerate(script.get("scenes", [])))
        try:
            r = chat_json(cfg, "Reply with JSON only.", CRITIC.format(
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
    g.set_entry_point("planner")
    g.add_conditional_edges("planner", lambda s: "researcher" if s["novel"] or
                            s["topic_attempts"] >= ag["max_topic_retries"] else "planner")
    g.add_edge("researcher", "writer")
    g.add_edge("writer", "checker")
    g.add_node("story", story)

    def after_check(s: State) -> str:
        if s["approved"]:
            return "critic" if s.get("story_done") else "story"
        if s["rewrites"] >= ag["max_rewrites"]:
            return END
        return "writer" if s.get("structural") else "editor"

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
    oldest = min(last_used.values())
    return random.choice([f for f in formats if last_used[f["name"]] == oldest])


def write_script(cfg: dict, past_titles: list[str], log: Callable[[str], None] = print,
                 recent_formats: list[str] | None = None) -> dict:
    fmt = pick_format(cfg, recent_formats or [])
    log(f"    [Format] {fmt['name']}")
    graph = build_graph(cfg, log)
    final = graph.invoke({"past_titles": past_titles, "fmt": fmt}, {"recursion_limit": 60})
    if not final.get("approved"):
        raise RuntimeError("Fact-checker did not approve the script:\n" + final.get("feedback", ""))
    script = final["script"]
    script["title"] = _clean(script.get("title") or final["plan"]["title"])[:90]
    script["description"] = _clean(script.get("description", ""))
    script["scenes"] = [{"text": _clean(s["text"]), "search": _clean(s.get("search", "")) or "space"}
                        for s in script["scenes"] if _clean(s.get("text", ""))]
    script["tags"] = [_clean(t).lower() for t in script.get("tags", []) if _clean(t)][:15]
    script["sources"] = [{"title": s["title"], "url": s["url"]} for s in final["sources"]]
    script["format"] = fmt["name"]
    script["critic_avg"] = round(final.get("critic_avg", 0.0), 1)
    if not final.get("critic_ok"):
        raise CriticRejected(script, final.get("critic_avg", 0.0))
    return script
