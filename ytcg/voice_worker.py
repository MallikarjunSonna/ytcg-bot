"""Runs ON KAGGLE (free T4 GPU), not locally: reference voice clip(s) + text lines -> cloned narration wavs.

ytcg/voice_clone.py pushes this file as a PRIVATE kernel with the job pasted into JOBS and downloads the result.
Model: Chatterbox Multilingual V3 (MIT). Its inaudible watermark is left in place.
"""
import base64
import json
import os
import subprocess
import sys
import time

OUT = "/kaggle/working"
TMP = "/kaggle/temp/voice"
JOBS = None  # replaced by voice_clone.py: {"run", "refs": {name: flac_b64}, "lines": [{"id","ref","text","lang","exaggeration","cfg","seed"}]}

GEN = r'''
import json, sys, time, traceback
import torch, torchaudio as ta
from chatterbox.mtl_tts import ChatterboxMultilingualTTS
tmp, out = sys.argv[1:3]
job = json.load(open(f"{tmp}/job.json", encoding="utf-8"))
model = ChatterboxMultilingualTTS.from_pretrained(device="cuda", t3_model="v3")
done, errors, t0 = {}, {}, time.time()
for l in job["lines"]:
    try:
        torch.manual_seed(l["seed"])
        wav = model.generate(l["text"], language_id=l["lang"], audio_prompt_path=f"{tmp}/{l['ref']}.wav",
                             exaggeration=l["exaggeration"], cfg_weight=l["cfg"])
        ta.save(f"{out}/{l['id']}.wav", wav.cpu(), model.sr)
        done[l["id"]] = round(wav.shape[-1] / model.sr, 2)
    except Exception:
        errors[l["id"]] = traceback.format_exc()[-1500:]
json.dump({"run": job["run"], "seconds": done, "errors": errors, "generate_s": round(time.time() - t0)},
          open(f"{out}/report.json", "w"))
'''


def main():
    t0 = time.time()
    os.makedirs(TMP, exist_ok=True)
    try:
        for name, b64 in JOBS["refs"].items():
            with open(f"{TMP}/{name}.flac", "wb") as f:
                f.write(base64.b64decode(b64))
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", f"{TMP}/{name}.flac", f"{TMP}/{name}.wav"], check=True)
        json.dump({"run": JOBS["run"], "lines": JOBS["lines"]}, open(f"{TMP}/job.json", "w", encoding="utf-8"))
        open(f"{TMP}/gen.py", "w").write(GEN)
        # Own Python 3.11 environment: Chatterbox pins torch/transformers versions that differ from Kaggle's.
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
        subprocess.run(["uv", "venv", "-q", "--python", "3.11", f"{TMP}/venv"], check=True)
        py = f"{TMP}/venv/bin/python"
        subprocess.run(["uv", "pip", "install", "-q", "--python", py, "chatterbox-tts @ git+https://github.com/resemble-ai/chatterbox.git@cc812d31d4a9b05452a1b906b086f5417a4cbd4a", "setuptools<81"], check=True)
        p = subprocess.run([py, f"{TMP}/gen.py", TMP, OUT], capture_output=True, text=True)
        if p.returncode:
            raise RuntimeError(p.stderr[-3000:])
        rep = json.load(open(f"{OUT}/report.json"))
    except Exception as e:
        rep = {"run": JOBS["run"], "fatal": str(e)[-3000:]}
    rep["total_s"] = round(time.time() - t0)
    json.dump(rep, open(f"{OUT}/report.json", "w"), indent=1)


main()
