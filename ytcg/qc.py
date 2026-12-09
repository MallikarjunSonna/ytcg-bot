"""Automatic quality gate: a finished video is checked before it can be uploaded.

The script is already judged by the Fact-Checker and the Critic; this checks the file itself, so nothing broken
ever reaches the channel: length, resolution, sound present and audible, no long black stretches, no frozen video.
A failed check raises, and the run makes the Short again from a new topic (or a later run fills the slot).
"""
import re
import subprocess
from pathlib import Path

from .render import FFMPEG


def _probe(video: Path, *filters: str) -> str:
    args = [FFMPEG, "-hide_banner", "-i", str(video)]
    for f in filters:
        args += f.split()
    return subprocess.run(args + ["-f", "null", "-"], capture_output=True, text=True, errors="replace").stderr


def check(cfg: dict, video: Path, expect_seconds: float, size: tuple[int, int] | None = None,
          tolerance: float = 2.5) -> list[str]:
    """Problems found in the rendered file ([] = good to upload)."""
    v = cfg["video"]
    problems = []
    info = _probe(video, "-vf blackdetect=d=0.8:pic_th=0.97,freezedetect=n=0.001:d=4", "-af volumedetect")
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", info)
    seconds = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)) if m else 0.0
    if abs(seconds - expect_seconds) > tolerance:
        problems.append(f"length {seconds:.1f}s, expected {expect_seconds:.1f}s")
    want = size or tuple(v.get("output_size") or (v["width"], v["height"]))
    res = re.search(r"Video: .*?(\d{3,5})x(\d{3,5})", info)
    if not res or (int(res.group(1)), int(res.group(2))) != tuple(want):
        problems.append(f"resolution {res.group(0)[-11:] if res else '?'} instead of {want[0]}x{want[1]}")
    if "Audio:" not in info:
        problems.append("no sound track")
    else:
        mean = re.search(r"mean_volume: (-?[\d.]+) dB", info)
        if not mean or float(mean.group(1)) < -38:
            problems.append(f"sound too quiet ({mean.group(1) if mean else '?'} dB)")
    black = sum(float(x) for x in re.findall(r"black_duration:([\d.]+)", info))
    if black > max(1.5, 0.12 * max(seconds, 1)):
        problems.append(f"{black:.1f}s of black picture")
    frozen = sum(float(x) for x in re.findall(r"freeze_duration: ([\d.]+)", info))
    if frozen > 0.25 * max(seconds, 1):
        problems.append(f"{frozen:.1f}s of frozen picture")
    return problems
