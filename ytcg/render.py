"""Assemble the Short with FFmpeg: Ken Burns scenes + narration + optional music + captions."""
import random
import re
import shutil
import subprocess
from pathlib import Path

import imageio_ffmpeg

from .config import resolve

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def _run(args: list[str], cwd: Path) -> None:
    proc = subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", *args],
                          cwd=cwd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {proc.stderr[-2000:]}")


def _black_border_crop(clip: str, cwd: Path) -> str:
    """Crop filter that removes letterbox/pillarbox bars baked into a stock clip ("" if none)."""
    proc = subprocess.run([FFMPEG, "-hide_banner", "-t", "4", "-i", clip, "-vf", "cropdetect=24:2:0",
                           "-f", "null", "-"], cwd=cwd, capture_output=True, text=True)
    found = re.findall(r"crop=(\d+):(\d+):(\d+):(\d+)", proc.stderr)
    if not found:
        return ""
    w, h, x, y = map(int, found[-1])
    size = re.search(r", (\d{3,5})x(\d{3,5})", proc.stderr)
    if not size:
        return ""
    W, H = int(size.group(1)), int(size.group(2))
    # Only trim real bars (>2% of a side) and never more than a third of the frame.
    if (w < W * 0.98 or h < H * 0.98) and w > W * 0.66 and h > H * 0.66:
        return f"crop={w}:{h}:{x}:{y},"
    return ""


def _scene_clip(clip: str, out: str, seconds: float, v: dict, cwd: Path) -> None:
    """One full-screen scene: fill the frame (vertical or landscape), upscale with Lanczos, grade, sharpen.

    Encoded near-lossless (crf 12) because the final pass encodes again.
    """
    frames = max(1, round(seconds * v["fps"]))
    w, h = v["width"], v["height"]
    bars = _black_border_crop(clip, cwd) if v.get("cropdetect", True) else ""  # dark AI art isn't letterboxed
    vf = (f"{bars}"
          f"scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,crop={w}:{h},"
          f"fps={v['fps']},setsar=1,"
          f"{v.get('grade', 'null')},"                     # cinematic colour grade
          f"unsharp=5:5:0.6:5:5:0.0,"                      # recover detail lost in upscaling
          f"format=yuv420p")
    _run(["-stream_loop", "-1", "-i", clip, "-vf", vf, "-an", "-frames:v", str(frames),
          "-c:v", "libx264", "-preset", "veryfast", "-crf", "12", out], cwd)


def render(cfg: dict, work: Path, clips: list[Path], durations: list[float],
           voice_wav: Path, ass_file: Path | None, out_mp4: Path, video: dict | None = None,
           edge_fade: float = 0.0, fades: list[float] | None = None,
           bed_durations: list[float] | None = None) -> Path:
    """Crossfaded scenes + narration (+ music) (+ burned-in captions when `ass_file` is given).

    `video` overrides cfg["video"] (e.g. the 16:9 long-form settings); `edge_fade` fades the whole
    segment in from / out to black (used between long-form chapters).
    `fades` sets the transition after each clip (storytelling: hard cuts inside a line, short dissolves between
    lines); `bed_durations` are the narration lines, so the sound bed's hook/riser/boom follow the story while
    a whoosh marks every cut.
    """
    v = {**cfg["video"], **(video or {})}
    font = resolve(v["font_file"])
    (work / "fonts").mkdir(exist_ok=True)
    shutil.copy(font, work / "fonts" / font.name)

    fade = float(v.get("crossfade", 0.4))
    n = len(clips)
    fades = fades or [fade if i < n - 1 else 0.0 for i in range(n)]
    parts = []
    for i, (clip, dur) in enumerate(zip(clips, durations)):
        part = f"part_{i:02d}.mp4"
        # Every clip but the last runs its fade longer; the overlap keeps the total length = narration.
        # +0.15 s safety tail: clips are cut to whole frames, and a clip even 1 ms shorter than its transition
        # ends the whole video there (xfade stops). The tail is dropped by the transition / -shortest anyway.
        _scene_clip(clip.name, part, dur + fades[i] + (0.15 if i < n - 1 else 0.6), v, work)
        parts.append(part)

    inputs = []
    for part in parts:
        inputs += ["-i", part]
    inputs += ["-i", voice_wav.name]
    a = n  # audio input index
    # Crossfade chain: [0][1] -> x1, [x1][2] -> x2, ...
    chain, prev, offset = [], "0:v", 0.0
    for i in range(1, n):
        offset += durations[i - 1]
        chain.append(f"[{prev}][{i}:v]xfade=transition=fade:duration={fades[i - 1]:.3f}:offset={offset:.3f}[x{i}]")
        prev = f"x{i}"
    music = _pick_music(v)
    if music is None and v.get("ambience"):
        from .ambience import make_bed  # generated per video: drone + wind + hits timed to the scenes
        music = work / "bed.wav"
        cuts = list(__import__("itertools").accumulate(durations))[:-1] if bed_durations else []
        make_bed(bed_durations or durations, music, seed_text=work.name, style=v.get("ambience_style", "dark"),
                 cuts=cuts)
        inputs += ["-i", music.name]
        # Duck the bed under the narrator (sidechain), so the voice stays clear but pauses feel ominous.
        audio = (f"[{a}:a]asplit=2[vo][key];[{a + 1}:a]volume={v.get('ambience_volume', 0.3)}[bed];"
                 f"[bed][key]sidechaincompress=threshold=0.04:ratio=5:attack=30:release=450[duck];"
                 f"[vo][duck]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,"
                 f"alimiter=limit=0.95[a]")
    elif music:
        inputs += ["-stream_loop", "-1", "-i", str(music)]
        audio = (f"[{a + 1}:a]volume={v['music_volume']}[m];"
                 f"[{a}:a][m]amix=inputs=2:duration=first:dropout_transition=0[a]")
    else:
        audio = f"[{a}:a]anull[a]"
    # Relative paths avoid Windows drive-letter escaping inside the filter graph.
    # output_size upscales before the captions, so the text is drawn sharp at full resolution (e.g. 4K Shorts:
    # YouTube streams 4K uploads at a much higher bitrate, so even a 1080p render looks cleaner on phones).
    up = (f"scale={v['output_size'][0]}:{v['output_size'][1]}:flags=lanczos,unsharp=5:5:0.35,"
          if v.get("output_size") else "")
    vignette = up + ("vignette=angle=PI/6," if v.get("vignette", True) else "")
    captions = f"ass={ass_file.name}:fontsdir=fonts," if ass_file else ""
    total = sum(durations)
    fades = (f"fade=t=in:st=0:d={edge_fade},fade=t=out:st={max(0.0, total - edge_fade):.3f}:d={edge_fade},"
             if edge_fade else "")
    graph = ";".join([*chain,
                      f"[{prev}]{vignette}{captions}{fades}scale=out_range=tv,format=yuv420p[v]",
                      audio])
    _run([*inputs, "-filter_complex", graph, "-map", "[v]", "-map", "[a]",
          "-c:v", "libx264", "-preset", v.get("preset", "medium"), "-crf", str(v.get("crf", 18)),
          "-profile:v", "high", "-level", "5.2", "-color_range", "tv",
          "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
          "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
          "-shortest", "-movflags", "+faststart",
          str(out_mp4.resolve())], work)
    for part in parts:  # intermediates are large at 4K
        (work / part).unlink(missing_ok=True)
    return out_mp4


def _pick_music(v: dict) -> Path | None:
    if not v.get("music_dir"):
        return None
    d = resolve(v["music_dir"])
    tracks = [p for p in d.glob("*") if p.suffix.lower() in (".mp3", ".wav", ".ogg")] if d.is_dir() else []
    return random.choice(tracks) if tracks else None
