"""Hindi narration with Chatterbox Multilingual V3 (MIT) on a plain CPU; runs in its own virtualenv (pinned torch).

  python ytcg/speak_cpu.py lines.json out_dir ref.flac [only_index]
Its inaudible watermark is left in place.
"""
import json
import os
import sys
import time

import torch
import torchaudio as ta

_load = torch.load
torch.load = lambda *a, **k: _load(*a, **{**k, "map_location": "cpu"})
from chatterbox.mtl_tts import ChatterboxMultilingualTTS  # noqa: E402

lines_file, out, ref = sys.argv[1:4]
lines = json.load(open(lines_file, encoding="utf-8"))
todo = [int(sys.argv[4])] if len(sys.argv) > 4 else range(len(lines))
torch.set_num_threads(os.cpu_count() or 4)
os.makedirs(out, exist_ok=True)
t = time.time()
model = ChatterboxMultilingualTTS.from_pretrained(device="cpu", t3_model="v3")
print(f"model ready in {time.time() - t:.0f} s", flush=True)
for i in todo:
    t = time.time()
    torch.manual_seed(11)
    wav = model.generate(lines[i], language_id="hi", audio_prompt_path=ref, exaggeration=0.6, temperature=0.7, cfg_weight=0.4)
    ta.save(f"{out}/v{i}.wav", wav.cpu(), model.sr)
    print(f"line {i}: {wav.shape[-1] / model.sr:.1f} s of speech in {time.time() - t:.0f} s", flush=True)
