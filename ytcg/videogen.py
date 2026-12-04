"""Real AI video for every scene: keyframe + motion prompt -> moving clip, on Kaggle's free T4 GPUs.

Free and open source: LTX-Video 2B (open weights) runs in a private Kaggle GPU kernel (ytcg/kaggle_worker.py).
One batch per video: the keyframes travel inside the kernel script, the kernel runs, the clips come back.
Needs KAGGLE_API_TOKEN (phone-verified account: GPU + internet). Free accounts may queue for a GPU, so the
wait is long (config `video_ai.timeout_min`).
"""
import base64
import io
import json
import math
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

from PIL import Image

from .render import FFMPEG

WORKER = Path(__file__).with_name("kaggle_worker.py")
FPS = 24
MAX_KERNEL_BYTES = 950_000   # Kaggle's kernel source limit is ~1 MB (measured: 1.0 MB ok, 1.2 MB rejected)


def enabled(cfg: dict) -> bool:
    return bool((cfg.get("video_ai") or {}).get("enabled") and os.environ.get("KAGGLE_API_TOKEN"))


def _kaggle(*args: str, check: bool = True, cwd: Path | None = None) -> str:
    """Kaggle CLI. File operations run inside `cwd` with relative paths (the CLI mangles Windows paths)."""
    p = subprocess.run([sys.executable, "-m", "kaggle.cli", *args], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", cwd=cwd, timeout=900)
    out = (p.stdout or "") + (p.stderr or "")
    if check and p.returncode != 0:
        raise RuntimeError(f"kaggle {' '.join(args[:2])} failed: {out.strip()[-600:]}")
    return out


def frames_for(seconds: float) -> int:
    """LTX needs 8k+1 frames; capped at 257 (~10.7 s), longer scenes are slowed a little to fit (fit_clip)."""
    return min(257, 8 * math.ceil(seconds * FPS / 8) + 1)


def _push_kernel(kdir: Path, log, minutes: int) -> None:
    end = time.time() + minutes * 60
    while True:
        out = _kaggle("kernels", "push", "-p", ".", "--accelerator", "NvidiaTeslaT4", check=False, cwd=kdir)
        if "successfully pushed" in out:
            return
        if "session count" in out.lower() and time.time() < end:  # both free GPU slots busy: wait our turn
            log("    [Video] Kaggle GPU slots busy; waiting...")
            time.sleep(60)
            continue
        raise RuntimeError(f"Kaggle kernel push failed: {out.strip()[-600:]}")


def animate_scenes(cfg: dict, items: list[dict], work: Path, log=print) -> dict[str, Path]:
    """items: [{"id", "image" (Path), "prompt", "seconds", "w", "h", "seed"}] -> {id: clip at least `seconds` long}.

    Raises when the batch fails entirely; returns only the clips that came back (the caller decides what to do
    with gaps).
    """
    va = cfg["video_ai"]
    user = va["kaggle_user"]
    k_slug = f"{user}/ytcg-video-{cfg['channel']['id']}"
    root = work / "kaggle"
    shutil.rmtree(root, ignore_errors=True)
    kdir, out = root / "kernel", root / "out"
    for d in (kdir, out):
        d.mkdir(parents=True)

    run = uuid.uuid4().hex[:12]
    imgs = [Image.open(it["image"]).convert("RGB").resize((it["w"], it["h"]), Image.LANCZOS) for it in items]
    worker = WORKER.read_text(encoding="utf-8")
    for q in (90, 84, 78, 72, 66, 60, 52):  # Kaggle rejects kernels over ~1 MB: shrink until the job fits
        jobs = []
        for it, img in zip(items, imgs):
            buf = io.BytesIO()
            img.save(buf, "WEBP", quality=q, method=6)
            jobs.append({"id": it["id"], "image_b64": base64.b64encode(buf.getvalue()).decode(),
                         "prompt": it["prompt"], "frames": frames_for(it["seconds"]),
                         "w": it["w"], "h": it["h"], "seed": int(it.get("seed", 7))})
        code = worker.replace("\nJOBS = None", "\nJOBS = " + json.dumps({"run": run, "fps": FPS, "jobs": jobs}), 1)
        if len(code.encode()) <= MAX_KERNEL_BYTES:
            break
    else:
        raise RuntimeError(f"{len(items)} keyframes do not fit in one Kaggle job ({len(code) / 1e6:.2f} MB)")
    (kdir / "run.py").write_text(code, encoding="utf-8")
    (kdir / "kernel-metadata.json").write_text(json.dumps({
        "id": k_slug, "title": k_slug.split("/")[1], "code_file": "run.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4", "dataset_sources": [], "competition_sources": [],
        "kernel_sources": [], "model_sources": []}))
    log(f"    [Video] Sending {len(jobs)} scene(s) to the Kaggle GPU ({len(code) / 1e6:.2f} MB job, WebP q{q})...")
    timeout = int(va.get("timeout_min", 150))
    _push_kernel(kdir, log, timeout)
    log("    [Video] Kaggle GPU job started (free tier may queue first)")

    t0, last, status = time.time(), "", ""
    while time.time() - t0 < timeout * 60:
        time.sleep(30)
        status = _kaggle("kernels", "status", k_slug, check=False)
        state = status.rsplit("Status.", 1)[-1].strip().strip('"').upper() if "Status." in status else status[-80:]
        if state != last:
            log(f"    [Video] {state.lower()} ({(time.time() - t0) / 60:.0f} min)")
            last = state
        if any(s in state for s in ("COMPLETE", "ERROR", "CANCEL")):
            break
    else:
        raise RuntimeError(f"Kaggle video job still not finished after {timeout} min")

    _kaggle("kernels", "output", k_slug, "-p", ".", check=False, cwd=out)
    rep = json.loads((out / "report.json").read_text()) if (out / "report.json").exists() else {}
    if rep.get("run") != run:
        raise RuntimeError(f"Kaggle job did not run this batch (status: {last}; report: {str(rep)[:200]})")
    clips = {}
    for it in items:
        raw = out / "clips" / f"{it['id']}.mp4"
        if raw.exists() and raw.stat().st_size > 10_000:
            clips[it["id"]] = fit_clip(raw, work / f"vid_{it['id']}.mp4", it["seconds"])
    log(f"    [Video] {len(clips)}/{len(items)} clip(s) back in {(time.time() - t0) / 60:.0f} min "
        f"(GPU work {rep.get('total_s', '?')} s)")
    shutil.rmtree(root, ignore_errors=True)  # raw clips + job copy: keep only the fitted clips
    return clips


def _duration(path: Path) -> float:
    p = subprocess.run([FFMPEG, "-hide_banner", "-i", str(path)], capture_output=True, text=True)
    import re
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", p.stderr)
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)) if m else 0.0


def fit_clip(src: Path, dst: Path, seconds: float) -> Path:
    """Make a clip at least `seconds` long without a visible loop: gently slow it down (motion-interpolated)."""
    have = _duration(src)
    if have >= seconds or have <= 0:
        shutil.move(str(src), dst)
        return dst
    k = seconds / have * 1.02
    vf = f"setpts={k:.4f}*PTS,minterpolate=fps=30:mi_mode=blend" if k < 1.6 else f"setpts={k:.4f}*PTS,fps=30"
    subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-i", str(src), "-vf", vf, "-an",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "14", str(dst)], check=True)
    return dst
