"""Bold, word-chunked captions as an ASS subtitle file.

Key words glow in the highlight colour: names (capitalised mid-sentence), numbers and quoted speech, so the eye
lands on what matters; lines without any get the old rhythm (every fourth chunk).
"""
import re


def _ts(t: float) -> str:
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h)}:{int(m):02d}:{s:05.2f}"


def _chunks(text: str, size: int = 3) -> list[str]:
    words = text.split()
    return [" ".join(words[i : i + size]) for i in range(0, len(words), size)]


def _keywords(scenes: list[dict]) -> set[str]:
    """Proper names: words that start with a capital letter somewhere other than the start of a sentence."""
    keys = set()
    for sc in scenes:
        words = sc["text"].split()
        for i, w in enumerate(words):
            clean = re.sub(r"[^A-Za-z'-]", "", w)
            starts = i == 0 or words[i - 1][-1:] in ".!?:" or words[i - 1][-1:] in "\"“"
            if len(clean) > 2 and clean[0].isupper() and not starts and clean.upper() != clean:
                keys.add(clean.lower())
    return keys


def _hot(chunk: str, keys: set[str]) -> bool:
    words = {re.sub(r"[^a-z'-]", "", w.lower()) for w in chunk.split()}
    return bool(re.search(r"\d", chunk) or words & keys or re.search("[\"“”]", chunk))


def write_ass(cfg: dict, scenes: list[dict], durations: list[float], out_path,
              speech: list[float] | None = None, names: list[str] | None = None) -> None:
    """`speech` = seconds of actual voice per line (without the pause after it), so captions keep time."""
    v = cfg["video"]
    k = v["width"] / 1080  # caption_size, outline and margins are specified for 1080p; scale for 4K
    size, outline, shadow, margin = round(v["caption_size"] * k), round(4 * k), round(2 * k), round(80 * k)
    # Small, out of the way: bottom (just above YouTube's title/channel overlay) or top; never across the middle.
    align = {"bottom": 2, "top": 8}.get(v.get("caption_position", "bottom"), 2)
    lift = round(v.get("caption_margin", 400) * k)
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {v['width']}
PlayResY: {v['height']}
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,{v['font_name']},{size},&H00FFFFFF,&H00FFFFFF,&H00000000,&H64000000,-1,0,0,0,100,100,0,0,1,{outline},{shadow},{align},{margin},{margin},{lift},1
Style: Hot,{v['font_name']},{size},{v.get('caption_hot', '&H0000E5FF')},&H00FFFFFF,&H00000000,&H64000000,-1,0,0,0,100,100,0,0,1,{outline},{shadow},{align},{margin},{margin},{lift},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines, t = [], 0.0
    keys = _keywords(scenes) | {w.lower() for n in names or [] for w in n.split() if len(w) > 2}
    for n_line, (scene, dur) in enumerate(zip(scenes, durations)):
        chunks = _chunks(scene["text"], v.get("caption_words", 3))
        weights = [len(c) + 2 for c in chunks]
        total = sum(weights)
        speak = min(dur, speech[n_line] + 0.05) if speech else dur * 0.97
        start = t
        any_hot = any(_hot(c, keys) for c in chunks)
        for i, (chunk, w) in enumerate(zip(chunks, weights)):
            end = start + speak * w / total
            hot = _hot(chunk, keys) if any_hot else i % 4 == 1  # else an occasional highlight keeps eyes moving
            style = "Hot" if hot else "Cap"
            pop = r"{\fscx80\fscy80\t(0,90,\fscx100\fscy100)}"
            text = chunk.upper().replace("{", "(").replace("}", ")").replace("...", "…")
            text = text.replace('"', "").replace("“", "").replace("”", "")  # quotes: the voice changes
            lines.append(f"Dialogue: 0,{_ts(start)},{_ts(end)},{style},,0,0,0,,{pop}{text}")
            start = end
        t += dur
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(header + "\n".join(lines) + "\n")
