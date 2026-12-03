"""AI keyframes for story channels: Cloudflare Workers AI (free daily allowance, open-weight FLUX models).

Needs CF_ACCOUNT_ID and CF_API_TOKEN (a token with the "Workers AI" permission) in the environment.

Consistency across a video: every prompt carries the channel's fixed style line, the same seed, and the same
written "look" for each character. With `character_refs`, each main character also gets one portrait first,
which is passed as a reference image into every scene that character appears in.
"""
import base64
import io
import os
import time
from pathlib import Path

import requests
from PIL import Image

API = "https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/{model}"
KLEIN = "@cf/black-forest-labs/flux-2-klein-4b"      # any size 256-1920, reference images, multipart input
SCHNELL = "@cf/black-forest-labs/flux-1-schnell"      # square only, JSON input: backup


def enabled() -> bool:
    return bool(os.getenv("CF_ACCOUNT_ID") and os.getenv("CF_API_TOKEN"))


def _post(model: str, **kw) -> bytes:
    url = API.format(account=os.environ["CF_ACCOUNT_ID"], model=model)
    headers = {"Authorization": f"Bearer {os.environ['CF_API_TOKEN']}"}
    last = None
    for attempt in range(4):
        try:
            r = requests.post(url, headers=headers, timeout=120, **kw)
        except requests.RequestException as e:
            last = str(e)
        else:
            if r.ok:
                data = r.json()
                img = (data.get("result") or {}).get("image") or data.get("image")
                if img:
                    return base64.b64decode(img)
                last = f"no image in response: {str(data)[:300]}"
            else:
                last = f"HTTP {r.status_code}: {r.text[:300]}"
                if r.status_code in (400, 401, 403):  # bad prompt / key / quota: retrying won't help
                    break
        time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"Image generation failed ({model}): {last}")


def generate(prompt: str, out: Path, width: int, height: int, seed: int,
             refs: list[Path] | None = None) -> Path:
    """One image at width x height (multiples of 16 work best). Falls back to the square model, cropped."""
    try:
        files = {"prompt": (None, prompt[:2000]), "width": (None, str(width)), "height": (None, str(height)),
                 "seed": (None, str(seed))}
        for i, ref in enumerate((refs or [])[:4]):
            files[f"input_image_{i}"] = (ref.name, ref.read_bytes(), "image/png")
        raw = _post(KLEIN, files=files)
    except RuntimeError as e:
        print(f"    [Images] {e}; trying the backup model")
        raw = _post(SCHNELL, json={"prompt": prompt[:2000], "steps": 8, "seed": seed})
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    if img.size != (width, height):  # backup model is square: centre-crop to the target ratio
        r = width / height
        w, h = img.size
        cw, ch = (int(h * r), h) if w / h > r else (w, int(w / r))
        img = img.crop(((w - cw) // 2, (h - ch) // 2, (w + cw) // 2, (h + ch) // 2)).resize(
            (width, height), Image.LANCZOS)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out, quality=95)
    return out


def scene_prompt(style: str, visual: str, cast: list[dict], with_refs: bool = False) -> str:
    """Style + shot + the fixed look of every character the shot names."""
    who = [c for c in cast if c.get("name") and c["name"].split()[0].lower() in visual.lower()]
    looks = "; ".join(f"{c['name']}: {c.get('look', '')}" for c in who)
    ref_note = (" Use the reference image(s) only for each character's identity (same face, hair, costume, colours);"
                " the pose, action, camera angle and setting come from this shot, not from the reference."
                if with_refs and who else "")
    return f"{visual}. {('Characters - ' + looks + '.') if looks else ''}{ref_note} Style: {style}"


def character_sheet(cast: list[dict], style: str, work: Path, seed: int) -> dict[str, Path]:
    """One 480x480 portrait per character (references must be under 512x512), reused in every scene."""
    refs = {}
    for i, c in enumerate(cast[:4]):
        if not c.get("name"):
            continue
        prompt = (f"Character portrait, chest-up, facing camera, plain dark background: {c['name']}, "
                  f"{c.get('look', '')}. Style: {style}")
        refs[c["name"]] = generate(prompt, work / f"ref_{i}.png", 480, 480, seed + 101 * (i + 1))
    return refs
