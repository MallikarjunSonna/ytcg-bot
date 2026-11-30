"""Builds the What If Cosmos brand: logo mark, profile photo and channel banner.

    python assets/branding/make_brand.py <4k_background_frame.png>

The logo is a bold "?" whose dot is a ringed planet ("What if" + "Cosmos").
Everything is drawn at 4x and downscaled, so edges are crisp.
"""
import math
import random
import sys
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter, ImageFont

HERE = Path(__file__).resolve().parent
FONT = str(HERE.parent / "fonts" / "Anton-Regular.ttf")
GOLD_TOP, GOLD_BOT = (255, 232, 92), (255, 140, 0)
NAVY, BLACK = (38, 22, 96), (4, 5, 16)


def vgrad(size, top, bottom):
    w, h = size
    g = Image.new("RGB", (1, h))
    for y in range(h):
        t = y / max(1, h - 1)
        g.putpixel((0, y), tuple(int(a + (b - a) * t) for a, b in zip(top, bottom)))
    return g.resize(size)


def radial(size, inner, outer, center=(0.5, 0.5), radius=0.75):
    w, h = size
    small = Image.new("RGB", (256, 256))
    cx, cy = center[0] * 255, center[1] * 255
    for y in range(256):
        for x in range(256):
            t = min(1.0, math.hypot(x - cx, y - cy) / (radius * 255))
            small.putpixel((x, y), tuple(int(a + (b - a) * t) for a, b in zip(inner, outer)))
    return small.resize(size, Image.BICUBIC)


def stars(img, n, seed=7, max_r=3):
    rnd = random.Random(seed)
    d = ImageDraw.Draw(img)
    w, h = img.size
    for _ in range(n):
        x, y, r = rnd.uniform(0, w), rnd.uniform(0, h), rnd.choice([1, 1, 1, 2, 2, max_r])
        a = rnd.randint(90, 255)
        d.ellipse((x - r, y - r, x + r, y + r), fill=(255, 255, 255, a))


def planet(size):
    """Ringed planet (RGBA, square `size`), ring tilted; back of the ring hidden behind the sphere."""
    S = size
    out = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    r = int(S * 0.27)
    c = S // 2
    sphere_mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(sphere_mask).ellipse((c - r, c - r, c + r, c + r), fill=255)
    body = radial((S, S), (190, 240, 255), (30, 90, 200), center=(0.40, 0.36), radius=0.40)
    shade = radial((S, S), (255, 255, 255), (0, 0, 0), center=(0.36, 0.34), radius=0.42).convert("L")
    body = ImageChops.multiply(body, Image.merge("RGB", [shade] * 3).point(lambda v: 120 + v * 135 // 255))

    def ring_layer(front: bool):
        layer = Image.new("RGBA", (S, S), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        rw, rh = int(S * 0.47), int(S * 0.13)
        for i, (col, wdt) in enumerate([((255, 214, 90, 255), int(S * 0.03)), ((255, 245, 200, 255), int(S * 0.012))]):
            d.ellipse((c - rw + i * S * 0.02, c - rh + i * S * 0.006, c + rw - i * S * 0.02, c + rh - i * S * 0.006),
                      outline=col, width=wdt)
        half = Image.new("L", (S, S), 0)
        ImageDraw.Draw(half).rectangle((0, c if front else 0, S, S if front else c), fill=255)
        layer.putalpha(ImageChops.multiply(layer.getchannel("A"), half))
        return layer.rotate(-18, resample=Image.BICUBIC, center=(c, c))

    out.alpha_composite(ring_layer(False))
    body_rgba = body.convert("RGBA")
    body_rgba.putalpha(sphere_mask)
    out.alpha_composite(body_rgba)
    out.alpha_composite(ring_layer(True))
    return out


def mark(size):
    """Transparent logo mark: gradient "?" hook + ringed-planet dot, with a soft glow."""
    S = size * 4
    canvas = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    f = ImageFont.truetype(FONT, int(S * 0.95))
    glyph = Image.new("L", (S, S), 0)
    ImageDraw.Draw(glyph).text((S // 2, S // 2), "?", font=f, fill=255, anchor="mm")
    box = glyph.getbbox()
    # Find the gap between the hook and the dot (first empty row scanning up from the bottom).
    rows = [glyph.crop((box[0], y, box[2], y + 1)).getbbox() is not None for y in range(box[1], box[3])]
    gap = next(i for i in range(len(rows) - 1, 0, -1) if not rows[i]) + box[1]
    dot_top = gap
    hook = glyph.copy()
    ImageDraw.Draw(hook).rectangle((0, dot_top, S, S), fill=0)
    hb = hook.getbbox()
    hook_h = hb[3] - hb[1]
    total_h = int(S * 0.82)
    scale = total_h / (hook_h * 1.42)
    hook = hook.crop(hb).resize((int((hb[2] - hb[0]) * scale), int(hook_h * scale)), Image.LANCZOS)
    hx = (S - hook.width) // 2
    hy = (S - total_h) // 2
    gold = vgrad(hook.size, GOLD_TOP, GOLD_BOT).convert("RGBA")
    gold.putalpha(hook)
    glow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    g2 = Image.new("RGBA", (S, S), (255, 170, 30, 0))
    g2.paste(Image.new("RGBA", hook.size, (255, 170, 30, 255)), (hx, hy), hook)
    glow.alpha_composite(g2.filter(ImageFilter.GaussianBlur(S * 0.03)))
    canvas.alpha_composite(glow)
    canvas.alpha_composite(gold, (hx, hy))
    p = planet(int(S * 0.46))
    # Stem centre = middle of the hook's lowest rows.
    low = hook.crop((0, int(hook.height * 0.9), hook.width, hook.height)).getbbox()
    stem_cx = hx + (low[0] + low[2]) // 2
    px = stem_cx - p.width // 2
    py = hy + hook.height + int(total_h * 0.03) - int(p.height * 0.22)
    canvas.alpha_composite(p, (px, max(0, min(py, S - p.height))))
    # Re-centre everything (hook + planet) in the square.
    bb = canvas.getbbox()
    centred = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    centred.alpha_composite(canvas.crop(bb), ((S - (bb[2] - bb[0])) // 2, (S - (bb[3] - bb[1])) // 2))
    canvas = centred
    return canvas.resize((size, size), Image.LANCZOS)


def profile(size=800):
    S = size * 2
    bg = radial((S, S), NAVY, BLACK, radius=0.62).convert("RGBA")
    stars(bg, 260, seed=3)
    nebula = radial((S, S), (120, 60, 200), (0, 0, 0), center=(0.7, 0.25), radius=0.5).convert("RGBA")
    bg = Image.blend(bg, ImageChops.screen(bg, nebula), 0.35)
    m = mark(int(S * 0.86))
    bg.alpha_composite(m, ((S - m.width) // 2, (S - m.height) // 2))
    return bg.convert("RGB").resize((size, size), Image.LANCZOS)


def banner(bg_path, size=(2560, 1440)):
    W, H = size
    bg = Image.open(bg_path).convert("RGB")
    bg = bg.resize((W, int(W * bg.height / bg.width)), Image.LANCZOS).crop((0, 0, W, H))
    bg = ImageEnhance.Color(bg).enhance(1.15).convert("RGBA")
    # Darken the right side so the text reads, keep the Earth/sunburst on the left.
    fade = Image.linear_gradient("L").rotate(90).resize((W, H))
    shade = Image.new("RGBA", (W, H), (0, 0, 8, 255))
    shade.putalpha(fade.point(lambda v: int(v * 0.70)))
    bg.alpha_composite(shade)
    # Safe area (visible on every device): 1546x423 centred.
    sx, sy, sw, sh = (W - 1546) // 2, (H - 423) // 2, 1546, 423
    m = mark(470)
    bg.alpha_composite(m, (sx - 10, sy + (sh - m.height) // 2))
    d = ImageDraw.Draw(bg)
    tx = sx - 10 + m.width + 30
    title_f = ImageFont.truetype(FONT, 168)
    sub_f = ImageFont.truetype(FONT, 58)
    title = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    td = ImageDraw.Draw(title)
    td.text((tx, sy + 70), "WHAT IF", font=title_f, fill=(255, 255, 255, 255))
    wif = td.textlength("WHAT IF ", font=title_f)
    td.text((tx + wif, sy + 70), "COSMOS", font=title_f, fill=GOLD_TOP + (255,))
    shadow = title.filter(ImageFilter.GaussianBlur(14))
    bg.alpha_composite(Image.eval(shadow, lambda v: v // 2))
    bg.alpha_composite(title)
    d.text((tx + 4, sy + 290), "MIND-BLOWING SPACE WHAT-IFS  ·  NEW SHORTS EVERY DAY", font=sub_f,
           fill=(220, 228, 255, 255))
    return bg.convert("RGB")


if __name__ == "__main__":
    mark(1024).save(HERE / "logo.png")
    profile().save(HERE / "profile.png", optimize=True)
    banner(sys.argv[1]).save(HERE / "banner.jpg", quality=93, optimize=True)
    print("saved logo.png, profile.png, banner.jpg")
