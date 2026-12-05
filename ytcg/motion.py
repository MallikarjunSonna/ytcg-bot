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


# 2.5D moves (depth parallax). Per move: zoom start/end, camera travel (x, y as a fraction of the frame), and how
# strongly near pixels move against far ones ("par", fraction of the frame width). Signs pick the direction.
DEPTH_MOVES = {
    "dolly_in":    {"z": (1.0, 1.10), "t": (0.0, 0.0), "par": 0.030, "radial": 0.05},
    "dolly_out":   {"z": (1.10, 1.0), "t": (0.0, 0.0), "par": 0.030, "radial": -0.05},
    "truck_left":  {"z": (1.05, 1.05), "t": (0.05, 0.0), "par": 0.035, "radial": 0.0},
    "truck_right": {"z": (1.05, 1.05), "t": (-0.05, 0.0), "par": 0.035, "radial": 0.0},
    "crane_up":    {"z": (1.06, 1.06), "t": (0.0, 0.045), "par": 0.030, "radial": 0.0},
    "crane_down":  {"z": (1.06, 1.06), "t": (0.0, -0.045), "par": 0.030, "radial": 0.0},
    "orbit":       {"z": (1.03, 1.09), "t": (0.04, 0.0), "par": 0.040, "radial": 0.03},
}
# Close-up framings cut from the same keyframe (centre x, centre y, size as a fraction of the image): the face
# and upper body usually sit in the top half of a vertical hero shot.
FRAMINGS = {"wide": None, "close": (0.5, 0.36, 0.70), "detail": (0.5, 0.58, 0.66)}


def plan_depth_moves(n: int, seed: str) -> list[str]:
    rnd = random.Random(seed)
    names = list(DEPTH_MOVES)
    out = ["dolly_in"]
    while len(out) < n:
        out.append(rnd.choice([m for m in names if m != out[-1]]))
    return out


def _framed(image: Path, framing) -> Image.Image:
    img = Image.open(image).convert("RGB")
    if not framing:
        return img
    cx, cy, s = framing
    W, H = img.size
    cw, ch = int(W * s), int(H * s)
    x0 = min(max(0, int(cx * W - cw / 2)), W - cw)
    y0 = min(max(0, int(cy * H - ch / 2)), H - ch)
    return img.crop((x0, y0, x0 + cw, y0 + ch))


def animate_depth(image: Path, out: Path, seconds: float, w: int, h: int, fps: int, move: str,
                  ember_clip: Path | None = None, flicker: bool = True, framing=None) -> Path:
    """Still -> 2.5D shot: a depth map moves near pixels more than far ones (real parallax, nothing warps much).

    Frames are rendered with OpenCV and piped into FFmpeg, which adds firelight flicker and embers.
    """
    import cv2

    from . import depth

    frames = max(2, round(seconds * fps))
    m = DEPTH_MOVES[move]
    margin = 1.14  # source is larger than the frame, so camera travel never shows an edge
    src = _framed(image, framing)
    sw, sh = round(w * margin), round(h * margin)
    sr = src.width / src.height
    if sr > sw / sh:  # cover: crop the long side to the frame's ratio
        cw = int(src.height * sw / sh)
        src = src.crop(((src.width - cw) // 2, 0, (src.width - cw) // 2 + cw, src.height))
    else:
        ch = int(src.width * sh / sw)
        src = src.crop((0, (src.height - ch) // 2, src.width, (src.height - ch) // 2 + ch))
    near = depth.estimate(src)
    img = np.asarray(src.resize((sw, sh), Image.LANCZOS), dtype=np.uint8)
    near = cv2.resize(near, (sw, sh), interpolation=cv2.INTER_LINEAR)
    # The warp is smooth (blurred depth), so its maps are computed at half resolution and scaled up: 4x less maths.
    hw, hh = w // 2, h // 2
    ox, oy = np.meshgrid((np.arange(hw, dtype=np.float32) + 0.5) * (w / hw) - w / 2,
                         (np.arange(hh, dtype=np.float32) + 0.5) * (h / hh) - h / 2)
    cx, cy = sw / 2, sh / 2
    fit = sw / (w * margin)  # source pixels per output pixel at zoom 1 (the frame shows 1/margin of the source)

    vf = []
    if flicker:
        vf.append("eq=brightness='0.018*sin(2*PI*t*0.9)+0.010*sin(2*PI*t*2.3)':eval=frame")
    args = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-"]
    if ember_clip:
        args += ["-stream_loop", "-1", "-i", str(ember_clip)]
        graph = (f"[0:v]{','.join(vf) or 'null'},format=gbrp[c];[1:v]scale={w}:{h},fps={fps},format=gbrp[e];"
                 f"[c][e]blend=all_mode=screen,format=yuv420p[v]")
    else:
        graph = f"[0:v]{','.join([*vf, 'format=yuv420p'])}[v]"
    proc = subprocess.Popen([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", *args, "-filter_complex", graph,
                             "-map", "[v]", "-frames:v", str(frames), "-c:v", "libx264", "-preset", "ultrafast",
                             "-crf", "12", str(out)], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for f in range(frames):
            p = f / (frames - 1)
            e = p * p * (3 - 2 * p)
            z = m["z"][0] + (m["z"][1] - m["z"][0]) * e
            k = fit / z
            tx, ty = m["t"]
            bx = ox * k + (cx + tx * w * fit * (e - 0.5))
            by = oy * k + (cy + ty * h * fit * (e - 0.5))
            d = cv2.remap(near, bx, by, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT) - 0.5
            norm = (tx * tx + ty * ty) ** 0.5
            par = m["par"] * w * fit * (e - 0.5) * 2  # -1..1 through the shot: the parallax swings past the centre
            rad = k * m["radial"] * e
            sx = bx - d * ((tx / norm * par if norm > 1e-5 else 0.0) + ox * rad)
            sy = by - d * ((ty / norm * par if norm > 1e-5 else 0.0) + oy * rad)
            sx = cv2.resize(sx, (w, h), interpolation=cv2.INTER_LINEAR)
            sy = cv2.resize(sy, (w, h), interpolation=cv2.INTER_LINEAR)
            frame = cv2.remap(img, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
    except BrokenPipeError:
        pass
    err = proc.stderr.read().decode("utf-8", "replace")
    if proc.wait() != 0:
        raise RuntimeError(f"depth animate failed: {err[-1500:]}")
    return out


def animate(image: Path, out: Path, seconds: float, w: int, h: int, fps: int, move: str,
            ember_clip: Path | None = None, flicker: bool = True, framing=None) -> Path:
    """Still -> moving shot of `seconds`. The image is upscaled 2x first so slow zooms don't stair-step."""
    if move in DEPTH_MOVES:
        try:
            return animate_depth(image, out, seconds, w, h, fps, move, ember_clip, flicker, framing)
        except Exception as e:  # never lose a video over the depth effect: fall back to a flat camera move
            print(f"    [Motion] depth move failed ({str(e)[:120]}); using a flat move")
            move = "push_in"
    if framing:  # close-up from the same keyframe
        framed = out.with_suffix(".framed.jpg")
        _framed(image, framing).save(framed, quality=95)
        image = framed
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
