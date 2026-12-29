"""The channel owner's own voice, cloned: one recording -> clean reference clips -> narration on Kaggle's free GPU.

Only ever use a voice whose owner agreed. The recording and clips stay in secrets/voice/ (gitignored: the repo is public).

  python -m ytcg.voice_clone prepare "path/to/recording.mp4"   # any audio or video file; picks the best clips
  python -m ytcg.voice_clone samples                           # 3 Hindi samples to listen to
"""
import base64
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

import numpy as np

from .render import FFMPEG
from .videogen import MAX_KERNEL_BYTES, _kaggle, _push_kernel

ROOT = Path(__file__).resolve().parent.parent
VOICE_DIR = ROOT / "secrets" / "voice"
WORKER = Path(__file__).with_name("voice_worker.py")
SR = 24000
CLIP_S = 12

SAMPLE_TEXT = ("अगर भारत के एक सौ चालीस करोड़ लोग एक साथ कूद जाएँ, तो क्या होगा? "
               "आपको लगेगा कि धरती हिल जाएगी। लेकिन सच सुनकर आप चौंक जाओगे!")


def prepare(src: Path, dst: Path = VOICE_DIR, count: int = 2) -> list[Path]:
    """Cut the `count` best non-overlapping clips: mostly speech, few gaps, no clipping."""
    raw = subprocess.run([FFMPEG, "-loglevel", "error", "-i", str(src), "-vn", "-ac", "1", "-ar", str(SR),
                          "-af", "highpass=f=70", "-f", "f32le", "-"], capture_output=True, check=True).stdout
    x = np.frombuffer(raw, np.float32)
    secs = len(x) / SR
    if secs < CLIP_S:
        raise SystemExit(f"Recording is only {secs:.0f} s; at least {CLIP_S} s of talking is needed.")
    hop = SR // 50
    rms = np.sqrt(np.mean(x[:len(x) // hop * hop].reshape(-1, hop) ** 2, axis=1) + 1e-12)
    db = 20 * np.log10(rms)
    noise, speech = np.percentile(db, 5), np.percentile(db, 90)
    voiced = db > speech - 20
    peak = float(np.abs(x).max())
    print(f"{secs:.0f} s, peak {peak:.2f}, speech {speech:.0f} dB, background {noise:.0f} dB (gap {speech - noise:.0f} dB)")
    if speech - noise < 25:
        print("WARNING: noisy recording (or almost no pauses); listen to the clips before using them.")
    n, scored = CLIP_S * 50, []
    for i in range(0, len(db) - n + 1, 10):
        seg = x[i * hop:(i + n) * hop]
        edges = voiced[i:i + 5].mean() + voiced[i + n - 5:i + n].mean()   # start and end in a pause, not mid-word
        scored.append((voiced[i:i + n].mean() - 0.15 * edges - 50 * np.mean(np.abs(seg) > 0.985), i))
    picks = []
    for _, i in sorted(scored, reverse=True):
        if all(abs(i - j) >= n for j in picks):
            picks.append(i)
        if len(picks) == count:
            break
    dst.mkdir(parents=True, exist_ok=True)
    for old in dst.glob("ref*.flac"):
        old.unlink()
    out = []
    for k, i in enumerate(picks, 1):
        seg = x[i * hop:(i + n) * hop]
        seg = seg * (0.8 / max(1e-6, float(np.abs(seg).max())))
        p = dst / f"ref{k}.flac"
        subprocess.run([FFMPEG, "-loglevel", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-",
                        "-sample_fmt", "s16", str(p)], input=seg.astype(np.float32).tobytes(), check=True)
        out.append(p)
        print(f"{p.name}: from {i / 50:.1f} s")
    return out


def synth(user: str, refs: dict[str, Path], lines: list[dict], out: Path, timeout_min: int = 90, log=print) -> dict[str, Path]:
    """lines: [{"id", "ref", "text", "lang", "exaggeration", "cfg", "seed"}] -> {id: wav}. Raises unless every line came back."""
    slug, run = f"{user}/ytcg-voice", uuid.uuid4().hex[:12]
    job = {"run": run, "refs": {k: base64.b64encode(p.read_bytes()).decode() for k, p in refs.items()}, "lines": lines}
    # repr of a JSON string: safe Python source whatever the text contains
    code = WORKER.read_text(encoding="utf-8").replace("\nJOBS = None", "\nJOBS = json.loads(" + repr(json.dumps(job)) + ")", 1)
    if len(code.encode()) > MAX_KERNEL_BYTES:
        raise RuntimeError(f"Voice job too big for Kaggle ({len(code) / 1e6:.2f} MB)")
    shutil.rmtree(out, ignore_errors=True)
    kdir, got = out / "kernel", out / "got"
    kdir.mkdir(parents=True)
    got.mkdir()
    (kdir / "run.py").write_text(code, encoding="utf-8")
    (kdir / "kernel-metadata.json").write_text(json.dumps({
        "id": slug, "title": "ytcg-voice", "code_file": "run.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": []}))
    _push_kernel(kdir, log, timeout_min)
    shutil.rmtree(kdir)   # holds a copy of the voice
    log("Kaggle voice job sent")
    end, last = time.time() + timeout_min * 60, ""
    while time.time() < end:
        time.sleep(20)
        status = _kaggle("kernels", "status", slug, check=False).strip()[-120:]
        if status != last:
            log(status)
            last = status
        if any(s in status.upper() for s in ("COMPLETE", "ERROR", "CANCEL")):
            break
    else:
        raise RuntimeError(f"Kaggle voice job not finished after {timeout_min} min")
    _kaggle("kernels", "output", slug, "-p", ".", check=False, cwd=got)
    rep = json.loads((got / "report.json").read_text()) if (got / "report.json").exists() else {}
    wavs = {l["id"]: got / f"{l['id']}.wav" for l in lines if (got / f"{l['id']}.wav").exists()}
    if rep.get("run") != run or len(wavs) != len(lines):
        raise RuntimeError(f"Voice job failed ({len(wavs)}/{len(lines)} lines): {json.dumps(rep)[-2500:]}")
    log(f"{len(wavs)} line(s) back; report: {json.dumps(rep)}")
    return wavs


def samples(user: str, voice_dir: Path = VOICE_DIR, out: Path | None = None) -> dict[str, Path]:
    refs = {p.stem: p for p in sorted(voice_dir.glob("ref*.flac"))}
    if not refs:
        raise SystemExit("No reference clips yet: run `prepare` first.")
    a, b = list(refs)[0], list(refs)[-1]
    base = {"text": SAMPLE_TEXT, "lang": "hi", "seed": 7}
    return synth(user, refs, [
        {**base, "id": "sample1_natural", "ref": a, "exaggeration": 0.5, "cfg": 0.5},
        {**base, "id": "sample2_energetic", "ref": a, "exaggeration": 0.7, "cfg": 0.3},
        {**base, "id": "sample3_other_clip", "ref": b, "exaggeration": 0.5, "cfg": 0.5}],
        out or ROOT / "output" / "voice_samples")


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    if sys.argv[1:2] == ["prepare"] and len(sys.argv) == 3:
        prepare(Path(sys.argv[2]))
    elif sys.argv[1:] == ["samples"]:
        samples(os.environ.get("KAGGLE_USER", "mallikarjunsonna"))
    else:
        raise SystemExit(__doc__)
