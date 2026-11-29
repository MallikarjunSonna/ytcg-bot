"""Assemble the Short with FFmpeg: Ken Burns scenes + narration + optional music + captions."""
import random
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


def _scene_clip(img: str, out: str, seconds: float, v: dict, idx: int, cwd: Path) -> None:
    frames = max(1, round(seconds * v["fps"]))
    w, h = v["width"], v["height"]
    if img.endswith(".mp4"):
        # Stock video: fill the vertical frame (center crop), trim to the scene, drop its audio.
        vf = (f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},"
              f"fps={v['fps']},setsar=1,format=yuv420p")
        _run(["-stream_loop", "-1", "-i", img, "-vf", vf, "-an", "-frames:v", str(frames),
              "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", out], cwd)
        return
    # Alternate zoom-in / zoom-out so consecutive scenes don't feel identical.
    if idx % 2 == 0:
        z = f"min(1+0.12*on/{frames},1.12)"
    else:
        z = f"max(1.12-0.12*on/{frames},1)"
    vf = (f"zoompan=z='{z}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
          f"d={frames}:s={w}x{h}:fps={v['fps']},format=yuv420p")
    _run(["-loop", "1", "-i", img, "-vf", vf, "-frames:v", str(frames),
          "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", out], cwd)


def render(cfg: dict, work: Path, images: list[Path], durations: list[float],
           voice_wav: Path, ass_file: Path, out_mp4: Path) -> Path:
    v = cfg["video"]
    font = resolve(v["font_file"])
    (work / "fonts").mkdir(exist_ok=True)
    shutil.copy(font, work / "fonts" / font.name)

    parts = []
    for i, (img, dur) in enumerate(zip(images, durations)):
        part = f"part_{i:02d}.mp4"
        _scene_clip(img.name, part, dur, v, i, work)
        parts.append(part)
    (work / "parts.txt").write_text("".join(f"file '{p}'\n" for p in parts), encoding="utf-8")

    inputs = ["-f", "concat", "-safe", "0", "-i", "parts.txt", "-i", voice_wav.name]
    music = _pick_music(v)
    if music:
        inputs += ["-stream_loop", "-1", "-i", str(music)]
        audio = (f"[2:a]volume={v['music_volume']}[m];"
                 f"[1:a][m]amix=inputs=2:duration=first:dropout_transition=0[a]")
    else:
        audio = "[1:a]anull[a]"
    # Relative paths avoid Windows drive-letter escaping inside the filter graph.
    graph = f"[0:v]ass={ass_file.name}:fontsdir=fonts,scale=out_range=tv,format=yuv420p[v];{audio}"
    _run([*inputs, "-filter_complex", graph, "-map", "[v]", "-map", "[a]",
          "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-color_range", "tv",
          "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
          "-shortest", "-movflags", "+faststart",
          str(out_mp4.resolve())], work)
    return out_mp4


def _pick_music(v: dict) -> Path | None:
    d = resolve(v.get("music_dir", ""))
    tracks = [p for p in d.glob("*") if p.suffix.lower() in (".mp3", ".wav", ".ogg")] if d.is_dir() else []
    return random.choice(tracks) if tracks else None
