"""Astra Chronicles brand: profile photo, channel banner, video watermark and transparent logo.

    python assets/branding/myth/make_brand_myth.py

Inputs (AI keyframes from ytcg/imagegen.py, kept so the brand can be rebuilt):
  emblem_source.jpg  - golden celestial arrow through a flaming chakra, on black
  banner_source.jpg  - Kurukshetra at dusk under a giant glowing chakra (1920x1088)
Title type: Cinzel (SIL OFL), assets/fonts/Cinzel.ttf.
"""
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter, ImageFont

HERE = Path(__file__).resolve().parent
FONT = HERE.parent.parent / "fonts" / "Cinzel.ttf"
GOLD_TOP, GOLD_BOT = (255, 226, 150), (214, 150, 40)


def font(size: int, weight: str = "Bold") -> ImageFont.FreeTypeFont:
    f = ImageFont.truetype(str(FONT), size)
    f.set_variation_by_name(weight)
    return f


def vgrad(size, top, bottom) -> Image.Image:
    g = Image.new("RGB", (1, 256))
    for y in range(256):
        g.putpixel((0, y), tuple(int(a + (b - a) * y / 255) for a, b in zip(top, bottom)))
    return g.resize(size, Image.BICUBIC)


def logo() -> Image.Image:
    """Emblem with black keyed out (alpha from brightness), trimmed to a square."""
    src = Image.open(HERE / "emblem_source.jpg").convert("RGB")
    alpha = src.convert("L").point(lambda v: 0 if v < 14 else min(255, int((v - 14) * 2.2)))
    rgba = src.copy()
    rgba.putalpha(alpha)
    bb = alpha.point(lambda v: 255 if v > 40 else 0).getbbox()
    side = int(max(bb[2] - bb[0], bb[3] - bb[1]) * 1.06)
    cx, cy = (bb[0] + bb[2]) // 2, (bb[1] + bb[3]) // 2
    sq = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    sq.alpha_composite(rgba.crop((cx - side // 2, cy - side // 2, cx + side // 2, cy + side // 2)))
    return sq


def profile(mark: Image.Image, size: int = 800) -> Image.Image:
    """Shown as a circle: emblem large in the middle, a faint warm glow behind it, near-black edge."""
    bg = Image.new("RGB", (size, size), (8, 7, 12))
    glow = Image.new("L", (size, size), 0)
    ImageDraw.Draw(glow).ellipse((size * 0.18, size * 0.18, size * 0.82, size * 0.82), fill=90)
    warm = Image.new("RGB", (size, size), (120, 70, 15))
    bg = Image.composite(warm, bg, glow.filter(ImageFilter.GaussianBlur(size * 0.12)))
    m = mark.resize((int(size * 0.84), int(size * 0.84)), Image.LANCZOS)
    out = bg.convert("RGBA")
    out.alpha_composite(m, ((size - m.width) // 2, (size - m.height) // 2))
    return out.convert("RGB")


def spaced(draw: ImageDraw.ImageDraw, text: str, f, tracking: int) -> int:
    return int(sum(draw.textlength(ch, font=f) for ch in text) + tracking * (len(text) - 1))


def draw_spaced(img: Image.Image, xy, text: str, f, tracking: int, fill) -> None:
    d = ImageDraw.Draw(img)
    x, y = xy
    for ch in text:
        d.text((x, y), ch, font=f, fill=fill)
        x += d.textlength(ch, font=f) + tracking


def banner(mark: Image.Image, size=(2560, 1440)) -> Image.Image:
    W, H = size
    src = Image.open(HERE / "banner_source.jpg").convert("RGB")
    bg = src.resize((W, int(W * src.height / src.width)), Image.LANCZOS)
    bg = bg.crop((0, (bg.height - H) // 2, W, (bg.height - H) // 2 + H))
    bg = ImageEnhance.Contrast(bg).enhance(1.05).convert("RGBA")
    # Darken a soft band behind the title so it reads over the light rays.
    band = Image.new("L", (W, H), 0)
    ImageDraw.Draw(band).ellipse((W * 0.18, 560, W * 0.82, 940), fill=170)
    shade = Image.new("RGBA", (W, H), (4, 5, 12, 255))
    shade.putalpha(band.filter(ImageFilter.GaussianBlur(90)))
    bg.alpha_composite(shade)
    # Title block, centred inside the 1546x423 safe area (x 507-2053, y 508-931).
    title_f, sub_f = font(112, "Bold"), font(33, "Regular")
    probe = ImageDraw.Draw(bg)
    title, tracking = "ASTRA CHRONICLES", 10
    tw = spaced(probe, title, title_f, tracking)
    m = mark.resize((132, 132), Image.LANCZOS)
    gap = 22
    total = m.width + gap + tw
    x0 = (W - total) // 2
    ty = 640
    text = Image.new("L", (W, H), 0)
    draw_spaced(text, (x0 + m.width + gap, ty), title, title_f, tracking, 255)
    tb = text.getbbox()
    shadow = Image.new("RGBA", (W, H), (0, 0, 0, 255))
    shadow.putalpha(text.filter(ImageFilter.GaussianBlur(16)).point(lambda v: int(v * 0.9)))
    bg.alpha_composite(shadow)
    halo = Image.new("RGBA", (W, H), (255, 170, 50, 255))
    halo.putalpha(text.filter(ImageFilter.GaussianBlur(22)).point(lambda v: int(v * 0.35)))
    bg.alpha_composite(halo)
    gold = vgrad((W, tb[3] - tb[1]), GOLD_TOP, GOLD_BOT).convert("RGBA")
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    layer.paste(gold, (0, tb[1]))
    layer.putalpha(text)
    bg.alpha_composite(layer)
    bg.alpha_composite(m, (x0, (tb[1] + tb[3]) // 2 - m.height // 2))
    sub = "UNTOLD LEGENDS OF INDIAN MYTHOLOGY  ·  NEW SHORTS EVERY DAY"
    sw = spaced(probe, sub, sub_f, 3)
    sl = Image.new("L", (W, H), 0)
    draw_spaced(sl, ((W - sw) // 2, tb[3] + 34), sub, sub_f, 3, 255)
    sh2 = Image.new("RGBA", (W, H), (0, 0, 0, 255))
    sh2.putalpha(sl.filter(ImageFilter.GaussianBlur(8)).point(lambda v: int(v * 0.9)))
    bg.alpha_composite(sh2)
    ink = Image.new("RGBA", (W, H), (236, 228, 210, 255))
    ink.putalpha(sl)
    bg.alpha_composite(ink)
    return bg.convert("RGB")


def watermark(mark: Image.Image) -> Image.Image:
    """150x150 player watermark (subscribe button): emblem on transparent."""
    return mark.resize((150, 150), Image.LANCZOS)


if __name__ == "__main__":
    mk = logo()
    mk.resize((1024, 1024), Image.LANCZOS).save(HERE / "logo.png")
    profile(mk).save(HERE / "profile.png", optimize=True)
    banner(mk).save(HERE / "banner.jpg", quality=93, optimize=True)
    watermark(mk).save(HERE / "watermark.png")
    print("Wrote logo.png, profile.png, banner.jpg, watermark.png in", HERE)
