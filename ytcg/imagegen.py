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


class QuotaExhausted(RuntimeError):
    """Cloudflare's free daily allowance (10,000 neurons, shared by every channel) is used up: retrying is waste."""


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
                if r.status_code == 429 and ("4006" in r.text or "daily free allocation" in r.text):
                    raise QuotaExhausted("Cloudflare free daily image allowance used up")
                if r.status_code in (400, 401, 403):  # bad prompt / key / quota: retrying won't help
                    break
        time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"Image generation failed ({model}): {last}")


def generate(prompt: str, out: Path, width: int, height: int, seed: int,
             refs: list[Path] | None = None) -> Path:
    """One image at width x height (multiples of 16 work best).

    The safety filter sometimes flags harmless battle shots, so a flagged image is retried with a new seed, then
    with a calmer prompt and no references, then on the square backup model (cropped).
    """
    def klein(p: str, s: int, use_refs: bool) -> bytes:
        files = {"prompt": (None, p[:2000]), "width": (None, str(width)), "height": (None, str(height)),
                 "seed": (None, str(s))}
        for i, ref in enumerate((refs or [])[:4] if use_refs else []):
            files[f"input_image_{i}"] = (ref.name, ref.read_bytes(), "image/png")
        return _post(KLEIN, files=files)

    calm = (prompt + " Calm, dignified, non-violent composition, no blood, no injury, fully clothed.")
    attempts = [lambda: klein(prompt, seed, True), lambda: klein(prompt, seed + 7919, True),
                lambda: klein(calm, seed + 15887, False),
                lambda: _post(SCHNELL, json={"prompt": calm[:2000], "steps": 8})]  # schnell takes no seed
    raw, errors = None, []
    for attempt in attempts:
        try:
            raw = attempt()
            break
        except QuotaExhausted:
            raise
        except RuntimeError as e:
            errors.append(str(e)[:160])
            print(f"    [Images] retrying ({str(e)[:110]})")
    if raw is None:
        raise RuntimeError("Image generation failed: " + " | ".join(errors))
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


def quota_left() -> bool:
    """Cheap check (one tiny 1-step image) before spending LLM calls on a script that could not be drawn."""
    try:
        _post(SCHNELL, json={"prompt": "dot", "steps": 1})
    except QuotaExhausted:
        return False
    except RuntimeError:
        pass  # other errors: let the real run decide
    return True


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
