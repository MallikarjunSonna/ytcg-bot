"""No repeated videos: the same subject (Cosmos) or the same character (Astra) never comes back too soon.

Title similarity alone let "Sun as a Basketball" and "Stacking Earths to the Sun" through, and the topic bank let
Karna and Ravana return two days later with a different story. Here the subject of every recent video is blocked:
- space channels: every space subject named in a recent title (black hole, the Sun, Jupiter, ...);
- story channels with a topic bank: the main character (first Wikipedia article of the topic).
"""
import re
from datetime import datetime, timedelta

# Canonical subject -> pattern. Earth is left out on purpose: it is the yardstick of almost every space video.
SPACE_SUBJECTS = {
    "the Sun": r"\bsun\b|\bsolar (?:mass|radius|flare|storm|wind)",
    "the Moon": r"\bmoon\b|\blunar\b",
    "Mercury": r"\bmercury\b", "Venus": r"\bvenus\b", "Mars": r"\bmars\b|\bmartian",
    "Jupiter": r"\bjupiter|great red spot", "Saturn": r"\bsaturn", "Uranus": r"\buranus", "Neptune": r"\bneptune",
    "Pluto": r"\bpluto", "black holes": r"black hole|event horizon|spaghettif|singularity",
    "neutron stars": r"neutron star", "magnetars": r"magnetar", "pulsars": r"pulsar",
    "white dwarfs": r"white dwarf", "red giants": r"red giant", "supernovae": r"supernova|\bnova\b|dying star",
    "quasars": r"quasar", "the Milky Way": r"milky way", "Andromeda": r"andromeda", "galaxies": r"galax",
    "nebulae": r"nebula", "comets": r"\bcomet", "asteroids": r"asteroid", "meteors": r"meteor",
    "exoplanets": r"exoplanet|rogue planet|twin planet", "dark matter": r"dark matter", "dark energy": r"dark energy",
    "the Big Bang": r"big bang", "wormholes": r"wormhole", "time dilation": r"time dilation|time slow",
    "light speed": r"speed of light|light speed|light-speed", "gravity": r"\bgravity\b|zero-g|weightless",
    "planet rings": r"\brings?\b", "magnetic fields": r"magnetic field|magnetosphere|aurora",
    "Europa": r"\beuropa", "Titan": r"\btitan\b", "Io": r"\bio\b", "Enceladus": r"enceladus",
    "Ganymede": r"ganymede", "the ISS": r"space station|\biss\b", "astronauts": r"astronaut|spacewalk",
    "binary stars": r"binary star|twin sun|two suns", "eclipses": r"eclipse", "tides": r"\btides?\b|tidal",
    "cosmic rays": r"cosmic ray|gamma.ray", "the Oort cloud": r"oort|kuiper", "the solar system": r"solar system",
}


def space_subjects(text: str) -> set[str]:
    t = (text or "").lower()
    return {name for name, pat in SPACE_SUBJECTS.items() if re.search(pat, t)}


def _recent(history: list[dict], days: int) -> list[dict]:
    since = datetime.now() - timedelta(days=days)
    out = []
    for h in history:
        try:
            if datetime.fromisoformat(str(h.get("created"))[:19]) >= since:
                out.append(h)
        except ValueError:
            continue
    return out


def main_character(topic: dict) -> str:
    return (topic.get("wiki") or [topic.get("name", "")])[0].strip().lower()


def figures(topic: dict) -> set[str]:
    """Every person/place article of a topic: a Hanuman cameo right after a Hanuman story is still a repeat."""
    return {w.strip().lower() for w in topic.get("wiki") or []} | {main_character(topic)}


def avoid(cfg: dict, history: list[dict], topics: list[dict]) -> dict:
    """What the next video may not be about: {'subjects': set, 'characters': set}."""
    rep = cfg.get("repeats") or {}
    if cfg["channel"].get("topic_source") == "live":
        # Real events: each event id is used once (used_topics) and the kind of event rotates with the formats.
        return {"subjects": set(), "characters": set()}
    subjects, characters = set(), set()
    if not topics:  # free-topic (space) channel: block subjects
        for h in _recent(history, int(rep.get("subject_days", 10))):
            subjects |= space_subjects(h.get("title", ""))
        return {"subjects": subjects, "characters": characters}
    by_id = {t["id"]: t for t in topics}
    for h in _recent(history, int(rep.get("character_days", 30))):
        s = h.get("script") or {}
        topic = by_id.get(s.get("topic_id"))
        if topic:
            characters.add(main_character(topic))
        elif s.get("sources"):
            characters.add(str(s["sources"][0].get("title", "")).strip().lower())
        name = re.split(r"[:’'\s]", h.get("title", "").strip(), maxsplit=1)[0].lower()
        if name and topics and any(main_character(t) == name for t in topics):
            characters.add(name)
    characters.discard("")
    return {"subjects": subjects, "characters": characters}


def repeats(plan_title: str, blocked: dict) -> set[str]:
    """Subjects in a planned title that a recent video already covered."""
    return space_subjects(plan_title) & set(blocked.get("subjects") or ())


def prompt_note(blocked: dict) -> str:
    parts = []
    if blocked.get("subjects"):
        parts.append("BANNED SUBJECTS (covered in the last days; the new video must not be about or mention any of "
                     "them in its title): " + ", ".join(sorted(blocked["subjects"])))
    if blocked.get("characters"):
        parts.append("BANNED CHARACTERS (already had a video recently; pick someone else): "
                     + ", ".join(sorted(blocked["characters"])))
    return ("\n\n" + "\n".join(parts)) if parts else ""
