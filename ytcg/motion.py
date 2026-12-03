"""Bring AI keyframes to life with FFmpeg: eased camera moves, drifting embers and firelight flicker.

No image-to-video model is involved (none is free without a GPU); the motion is deterministic, so every scene
moves smoothly and nothing warps.
"""
import math
import random
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .render import FFMPEG

# Camera moves, eased (smoothstep). P = progress 0..1 through the shot; zoom >= 1 so the frame stays covered.
_E = "(({p})*({p})*(3-2*({p})))"
MOVES = {
    "push_in":    ("1+0.14*{e}", "iw/2-(iw/zoom/2)", "ih/2-(ih/zoom/2)"),
    "pull_out":   ("1.16-0.14*{e}", "iw/2-(iw/zoom/2)", "ih/2-(ih/zoom/2)"),
    "rise":       ("1.12", "iw/2-(iw/zoom/2)", "(ih-ih/zoom)*(1-{e})"),        # tilt up: reveal a tall figure
    "descend":    ("1.12", "iw/2-(iw/zoom/2)", "(ih-ih/zoom)*{e}"),
    "drift_left": ("1.14", "(iw-iw/zoom)*(1-{e})", "ih/2-(ih/zoom/2)"),
    "drift_right": ("1.14", "(iw-iw/zoom)*{e}", "ih/2-(ih/zoom/2)"),
    "push_rise":  ("1.04+0.12*{e}", "iw/2-(iw/zoom/2)", "(ih-ih/zoom)*(0.7-0.4*{e})"),
}


def plan_moves(n: int, seed: str) -> list[str]:
    """One move per scene: the hook pushes in; after that no move repeats back-to-back."""
    rnd = random.Random(seed)
    names = list(MOVES)
    out = ["push_in"]
    while len(out) < n:
        out.append(rnd.choice([m for m in names if m != out[-1]]))
    return out


def embers(out: Path, w: int = 540, h: int = 960, fps: int = 30, seconds: int = 4, seed: int = 7) -> Path:
    """A seamless loop of glowing embers rising on black (blended with 'screen', so black = invisible)."""
    if out.exists():
        return out
    rnd = random.Random(seed)
    n_frames = fps * seconds
    parts = []
    for _ in range(46):
        parts.append({
            "x": rnd.uniform(0, w), "y": rnd.uniform(0, h),
            "rise": h * rnd.choice([1, 1, 2]),             # whole screen heights per loop -> seamless wrap
            "sway": rnd.uniform(4, 18), "sway_k": rnd.choice([1, 2, 3]), "phase": rnd.uniform(0, 6.28),
            "r": rnd.choice([1.0, 1.2, 1.5, 2.0, 2.6]),
            "col": rnd.choice([(255, 170, 60), (255, 120, 30), (255, 210, 120)]),
            "tw": rnd.choice([1, 2, 3]),
        })
    proc = subprocess.Popen([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
                             "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
                             "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p",
                             str(out)], stdin=subprocess.PIPE)
    for f in range(n_frames):
        t = f / n_frames
        img = Image.new("RGB", (w, h))
        d = ImageDraw.Draw(img)
        for p in parts:
            y = (p["y"] - p["rise"] * t) % h
            x = p["x"] + p["sway"] * math.sin(2 * math.pi * p["sway_k"] * t + p["phase"])
            a = 0.55 + 0.45 * math.sin(2 * math.pi * p["tw"] * t + p["phase"])
            fade = min(1.0, y / (h * 0.25))              # embers die out toward the top
            k = a * fade
            r = p["r"]
            d.ellipse((x - r, y - r, x + r, y + r), fill=tuple(int(c * k) for c in p["col"]))
        glow = img.filter(ImageFilter.GaussianBlur(2.2))
        arr = np.clip(np.asarray(img, dtype=np.uint16) + np.asarray(glow, dtype=np.uint16) * 2, 0, 255)
        proc.stdin.write(arr.astype(np.uint8).tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("embers render failed")
    return out


def animate(image: Path, out: Path, seconds: float, w: int, h: int, fps: int, move: str,
            ember_clip: Path | None = None, flicker: bool = True) -> Path:
    """Still -> moving shot of `seconds`. The image is upscaled 2x first so slow zooms don't stair-step."""
    frames = max(2, round(seconds * fps))
    z, x, y = (s.format(e=_E.format(p=f"on/{frames - 1}")) for s in MOVES[move])
    cam = (f"scale={w * 2}:{h * 2}:force_original_aspect_ratio=increase:flags=lanczos,crop={w * 2}:{h * 2},"
           f"zoompan=z='{z}':x='{x}':y='{y}':d={frames}:s={w}x{h}:fps={fps},setsar=1")
    if flicker:  # firelight: two slow, uneven waves (never a strobe)
        cam += ",eq=brightness='0.018*sin(2*PI*t*0.9)+0.010*sin(2*PI*t*2.3)':eval=frame"
    args = ["-loop", "1", "-i", str(image)]
    if ember_clip:
        args += ["-stream_loop", "-1", "-i", str(ember_clip)]
        graph = (f"[0:v]{cam},format=gbrp[c];[1:v]scale={w}:{h},fps={fps},format=gbrp[e];"
                 f"[c][e]blend=all_mode=screen,format=yuv420p[v]")
    else:
        graph = f"[0:v]{cam},format=yuv420p[v]"
    proc = subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", *args, "-filter_complex", graph,
                           "-map", "[v]", "-frames:v", str(frames), "-c:v", "libx264", "-preset", "veryfast",
                           "-crf", "14", str(out)], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"animate failed: {proc.stderr[-1500:]}")
    return out
