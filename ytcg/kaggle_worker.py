"""Runs ON KAGGLE (free T4 x2 GPU), not locally: keyframe + motion prompt -> real video clip (LTX-Video 2B).

ytcg/videogen.py pushes this file as a private GPU script kernel with the job (prompts + base64 keyframes) pasted
into JOBS below, and downloads /kaggle/working/clips/*.mp4 when it finishes. (Kaggle dataset uploads hang on
Windows, and embedding keeps one run = one self-contained kernel version.)

Flow: install -> encode every prompt once with the T5 text encoder -> free it -> one generator process per GPU
(transformer + VAE only, fp16: the T4 has no fast bf16, and fp16 enables memory-efficient attention).
"""
import glob
import json
import os
import subprocess
import sys
import time
import traceback

OUT = "/kaggle/working"
CKPT_REPO, CKPT_FILE = "Lightricks/LTX-Video", "ltxv-2b-0.9.8-distilled.safetensors"
BASE = "Lightricks/LTX-Video-0.9.5"            # diffusers layout: T5 text encoder, tokenizer, scheduler
TIMESTEPS = [1000, 993, 987, 981, 975, 909, 725, 0.03]   # the distilled model's 8-step schedule
IN = "/kaggle/temp/in"
JOBS = None  # replaced by videogen.py: {"run", "fps", "jobs": [{"id", "image_b64", "prompt", "frames", "w", "h", "seed"}]}
NEGATIVE = "worst quality, inconsistent motion, blurry, jittery, distorted, deformed face, warped hands"


def _report(**kw):
    path = f"{OUT}/report.json"
    data = json.load(open(path)) if os.path.exists(path) else {}
    data.update(kw)
    json.dump(data, open(path, "w"), indent=1)


def _job_file():
    return f"{IN}/jobs.json"


def _unpack():
    import base64
    os.makedirs(IN, exist_ok=True)
    jobs = []
    for j in JOBS["jobs"]:
        j = dict(j)
        name = f"{j['id']}.webp"
        with open(f"{IN}/{name}", "wb") as f:
            f.write(base64.b64decode(j.pop("image_b64")))
        jobs.append({**j, "image": name})
    spec = {**JOBS, "jobs": jobs}
    json.dump(spec, open(_job_file(), "w"))
    return spec


def _pipe(with_text: bool, with_video: bool, dtype):
    from diffusers import AutoencoderKLLTXVideo, LTXConditionPipeline, LTXVideoTransformer3DModel
    from huggingface_hub import hf_hub_download
    kw = {}
    if with_video:
        ck = hf_hub_download(CKPT_REPO, CKPT_FILE)
        kw["transformer"] = LTXVideoTransformer3DModel.from_single_file(ck, torch_dtype=dtype)
        kw["vae"] = AutoencoderKLLTXVideo.from_single_file(ck, torch_dtype=dtype)
    else:
        kw["transformer"] = kw["vae"] = None
    if not with_text:
        kw["text_encoder"] = kw["tokenizer"] = None
    return LTXConditionPipeline.from_pretrained(BASE, torch_dtype=dtype, **kw)


def encode(jobs, root):
    import torch
    pipe = _pipe(with_text=True, with_video=False, dtype=torch.float16).to("cuda:0")
    with torch.no_grad():
        for j in jobs:
            emb, mask, _, _ = pipe.encode_prompt(j["prompt"], do_classifier_free_guidance=False,
                                                 max_sequence_length=256, device="cuda:0")
            torch.save({"emb": emb.cpu(), "mask": mask.cpu()}, f"{root}/{j['id']}.pt")
    del pipe
    torch.cuda.empty_cache()


def generate(gpu: str, ids: list[str]):
    """Child process: one GPU, its share of the jobs."""
    import torch
    from diffusers.pipelines.ltx.pipeline_ltx_condition import LTXVideoCondition
    from diffusers.utils import export_to_video
    from PIL import Image
    spec = json.load(open(_job_file()))
    src = os.path.dirname(_job_file())
    jobs = {j["id"]: j for j in spec["jobs"]}
    pipe = _pipe(with_text=False, with_video=True, dtype=torch.float16).to("cuda")
    pipe.vae.enable_tiling()
    os.makedirs(f"{OUT}/clips", exist_ok=True)
    for jid in ids:
        j = jobs[jid]
        t = time.time()
        try:
            e = torch.load(f"/kaggle/temp/emb/{jid}.pt")
            img = Image.open(f"{src}/{j['image']}").convert("RGB").resize((j["w"], j["h"]), Image.LANCZOS)
            frames = pipe(conditions=[LTXVideoCondition(image=img, frame_index=0)],
                          prompt_embeds=e["emb"].to("cuda", torch.float16),
                          prompt_attention_mask=e["mask"].to("cuda"),
                          width=j["w"], height=j["h"], num_frames=j["frames"], guidance_scale=1.0,
                          timesteps=TIMESTEPS, decode_timestep=0.05, decode_noise_scale=0.025,
                          image_cond_noise_scale=0.0, generator=torch.Generator("cuda").manual_seed(j["seed"]),
                          output_type="pil").frames[0]
            export_to_video(frames, f"{OUT}/clips/{jid}.mp4", fps=spec.get("fps", 24))
            print(f"[gpu{gpu}] {jid} {j['frames']}f {time.time() - t:.0f}s", flush=True)
        except Exception:
            print(f"[gpu{gpu}] {jid} FAILED\n{traceback.format_exc()[-1500:]}", flush=True)
            torch.cuda.empty_cache()


def main():
    t0 = time.time()
    spec = _unpack()
    _report(run=spec["run"], started=t0)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "diffusers>=0.34", "transformers<5",
                    "accelerate", "sentencepiece", "imageio-ffmpeg"], check=False)
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    import torch
    n_gpu = max(1, torch.cuda.device_count())
    os.makedirs("/kaggle/temp/emb", exist_ok=True)
    encode(spec["jobs"], "/kaggle/temp/emb")
    _report(encode_s=round(time.time() - t0))
    # Balance the GPUs by frame count (longest first).
    shares = [[] for _ in range(n_gpu)]
    load = [0] * n_gpu
    for j in sorted(spec["jobs"], key=lambda j: -j["frames"]):
        k = load.index(min(load))
        shares[k].append(j["id"])
        load[k] += j["frames"]
    procs = []
    for g, ids in enumerate(shares):
        if ids:
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(g)}
            procs.append(subprocess.Popen([sys.executable, __file__, "gen", str(g), ",".join(ids)], env=env))
    for p in procs:
        p.wait()
    done = sorted(os.path.basename(p)[:-4] for p in glob.glob(f"{OUT}/clips/*.mp4"))
    _report(done=done, total_s=round(time.time() - t0), gpus=n_gpu)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "gen":
        generate(sys.argv[2], sys.argv[3].split(","))
    else:
        main()
