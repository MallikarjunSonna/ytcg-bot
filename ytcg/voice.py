"""Narration with Kokoro (open-source TTS, runs on CPU).

Storytelling delivery: a longer beat after the hook and a held breath before the twist (the last line), and
words a character says in double quotes are spoken in that character's own voice (voice.character_voices).
"""
import re

import numpy as np
import soundfile as sf
from kokoro_onnx import Kokoro

from .config import resolve

GAP_SECONDS = 0.18

_engine = None


def _kokoro(cfg: dict) -> Kokoro:
    global _engine
    if _engine is None:
        v = cfg["voice"]
        _engine = Kokoro(str(resolve(v["model_path"])), str(resolve(v["voices_path"])))
    return _engine


_QUOTE = re.compile(r'["“]([^"”]{2,})["”]')
_FEMALE = re.compile(r"\b(she|her|woman|women|goddess|queen|princess|mother|daughter|wife|sister|maiden|devi)\b", re.I)


def _speaker_voice(before: str, cast: list[dict], voices: dict) -> str | None:
    """The voice for a quoted line: the last cast member named before the quote (else the first one)."""
    if not voices:
        return None
    who = None
    for c in cast:
        first = str(c.get("name", "")).split()[0].lower() if c.get("name") else ""
        pos = before.lower().rfind(first) if first else -1
        if pos >= 0 and (who is None or pos > who[0]):
            who = (pos, c)
    person = who[1] if who else (cast[0] if cast else {})
    female = bool(_FEMALE.search(f"{person.get('name', '')} {person.get('look', '')}"))
    return voices.get("female" if female else "male")


def _segments(text: str, cast: list[dict], voices: dict) -> list[tuple[str, str | None]]:
    """Split a line into (text, voice) parts: narration (None = narrator) and quoted character speech."""
    if not voices or not _QUOTE.search(text):
        return [(text, None)]
    out, pos = [], 0
    for m in _QUOTE.finditer(text):
        if text[pos:m.start()].strip():
            out.append((text[pos:m.start()].strip(), None))
        out.append((m.group(1).strip(), _speaker_voice(text[:m.start()], cast, voices)))
        pos = m.end()
    if text[pos:].strip(" .,"):
        out.append((text[pos:].strip(), None))
    return out


def narrate(cfg: dict, scenes: list[dict], out_wav, speed: float | None = None,
            cast: list[dict] | None = None) -> list[float]:
    """Synthesize every scene, write one WAV, and return each scene's duration in seconds."""
    v = cfg["voice"]
    name = v.get("engine", "kokoro")
    engine = _kokoro(cfg) if name == "kokoro" else None
    chunks, durations, speech, sr = [], [], [], 24000
    for scene in scenes:
        text = scene["text"]
        if v.get("lang") == "hi":  # captions show "1941"; the narrator says "उन्नीस सौ इकतालीस"
            from .hindi_numbers import spell_numbers
            text = spell_numbers(text)
        if engine is not None:
            parts = []
            for seg, who in _segments(text, cast or [], v.get("character_voices") or {}):
                voice = who or v["voice"]
                lang = "en-gb" if voice[:2] in ("bf", "bm") else v["lang"]
                audio, sr = engine.create(seg, voice=voice, speed=speed or v["speed"], lang=lang)
                parts += [audio, np.zeros(int(sr * 0.12), dtype=audio.dtype)]
            samples = np.concatenate(parts[:-1])
        else:  # other open-source engines (e.g. Veena via llama.cpp); heavy deps load only here
            try:
                if name == "deepgram":
                    from .deepgram import synth
                    samples, sr = synth(text, v["voice"])
                else:
                    from .tts_engines import synth
                    samples, sr = synth(name, text, v, speed or v["speed"])
                samples = np.asarray(samples, dtype=np.float32)
            except Exception as e:
                if not v.get("fallback"):
                    raise
                # Never miss a day: the whole video switches to the backup voice (one narrator per video)
                print(f"    Voice engine '{name}' failed ({e}); using backup voice {v['fallback']['voice']}")
                return narrate({**cfg, "voice": {**v, **v["fallback"], "fallback": None}}, scenes, out_wav, speed)
        i = len(durations)
        pause = v.get("gap", GAP_SECONDS)
        if i == 0:
            pause = max(pause, v.get("hook_pause", pause))  # let the hook land
        elif i == len(scenes) - 2:
            pause = max(pause, v.get("twist_pause", pause))  # hold the breath before the twist
        gap = np.zeros(int(sr * pause), dtype=samples.dtype)
        chunks += [samples, gap]
        durations.append((len(samples) + len(gap)) / sr)
        speech.append(len(samples) / sr)
    sf.write(str(out_wav), np.concatenate(chunks), sr)
    narrate.speech = speech  # voice-only seconds per line (captions end with the words, not the pause)
    return durations
