"""Gehra Kissa brand: profile photo, channel banner and video watermark, drawn from scratch (no stock photos).

    python assets/branding/india/make_brand_india.py

The mark is a deep well seen from above: rings going down into the dark, a gold light at the bottom.
The profile photo is uploaded in Studio (no API); banner + watermark by `python -m ytcg --channel india channel`.
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).resolve().parent
FONT = HERE.parent.parent / "fonts" / "Cinzel.ttf"


def well(w: int, h: int, cx: float, cy: float, radius: float) -> Image.Image:
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.hypot(x - cx, y - cy) / radius
    a = np.arctan2(y - cy, x - cx)
    depth = np.log(np.maximum(r, 0.02)) * 5.2          # rings get closer together towards the bottom
    ring = np.abs((depth % 1) - 0.5) * 2               # 0 = edge of a step, 1 = middle of it
    lit = 0.55 + 0.45 * np.cos(a + 2.1)                # light falls from one side
    stone = (0.10 + 0.34 * ring ** 0.6 * lit) * np.clip(1.25 - 0.55 * r, 0.12, 1)
    glow = np.exp(-(r / 0.30) ** 2) * 1.25 + np.exp(-(r / 0.75) ** 2) * 0.28
    base = np.stack([stone * 0.42, stone * 0.62, stone * 0.95], -1)
    gold = np.stack([glow * 1.0, glow * 0.70, glow * 0.26], -1)
    img = np.clip(base + gold + np.random.default_rng(7).normal(0, 0.008, (h, w, 1)), 0, 1)
    return Image.fromarray((img ** 0.9 * 255).astype(np.uint8), "RGB")


def font(size: int) -> ImageFont.FreeTypeFont:
    f = ImageFont.truetype(str(FONT), size)
    f.set_variation_by_name("Bold")
    return f


def text(img: Image.Image, cy: int, words: str, size: int, gap: int, fill) -> None:
    f, d = font(size), ImageDraw.Draw(img)
    width = sum(d.textlength(c, font=f) for c in words) + gap * (len(words) - 1)
    layer = Image.new("L", img.size, 0)
    ld, x = ImageDraw.Draw(layer), (img.width - width) / 2
    for c in words:
        ld.text((x, cy), c, font=f, fill=255, anchor="lm")
        x += d.textlength(c, font=f) + gap
    img.paste((0, 0, 0), mask=layer.filter(ImageFilter.GaussianBlur(size / 5)))
    img.paste(fill, mask=layer)


if __name__ == "__main__":
    p = well(1600, 1600, 800, 800, 780).resize((800, 800), Image.LANCZOS)
    p.save(HERE / "profile.png")
    m = p.resize((150, 150), Image.LANCZOS).convert("RGBA")
    round_ = Image.new("L", (600, 600), 0)
    ImageDraw.Draw(round_).ellipse((4, 4, 596, 596), fill=255)
    m.putalpha(round_.resize((150, 150), Image.LANCZOS))
    m.save(HERE / "watermark.png")
    b = well(2560, 1440, 1280, 330, 760)
    dark = Image.new("L", b.size, 0)
    ImageDraw.Draw(dark).ellipse((420, 570, 2140, 920), fill=235)
    b.paste((5, 9, 18), mask=dark.filter(ImageFilter.GaussianBlur(70)))
    text(b, 690, "GEHRA KISSA", 138, 16, (255, 214, 130))
    text(b, 800, "PRAKRITI KE GEHRE RAAZ, ROZ SHAAM 7 BAJE", 36, 7, (226, 232, 242))
    b.save(HERE / "banner.jpg", quality=93)
