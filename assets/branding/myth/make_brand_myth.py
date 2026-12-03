"""Astra Chronicles brand: profile photo, channel banner and video watermark.

    python assets/branding/myth/make_brand_myth.py

Inputs (AI art from ytcg/imagegen.py, kept so the brand can be rebuilt or restyled):
  profile_source.jpg - warrior-archer portrait, glowing golden eyes, golden chakra halo (1024x1024)
  banner_source.jpg  - archer on a cliff firing a golden astra across a starry sky, temple on the right (1920x1088)
Title type: Cinzel (SIL OFL), assets/fonts/Cinzel.ttf. The profile photo is uploaded in Studio (no API);
banner + watermark are applied by `python -m ytcg --channel myth channel`.
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

HERE = Path(__file__).resolve().parent
FONT = HERE.parent.parent / "fonts" / "Cinzel.ttf"
GOLD_TOP, GOLD_BOT = (255, 236, 170), (222, 150, 40)


def font(size: int, weight: str = "Bold") -> ImageFont.FreeTypeFont:
    f = ImageFont.truetype(str(FONT), size)
    f.set_variation_by_name(weight)
    return f


def vgrad(size, top, bottom) -> Image.Image:
    g = Image.new("RGB", (1, 256))
    for y in range(256):
        g.putpixel((0, y), tuple(int(a + (b - a) * y / 255) for a, b in zip(top, bottom)))
    return g.resize(size, Image.BICUBIC)


def spaced_width(draw, text: str, f, tracking: int) -> int:
    return int(sum(draw.textlength(ch, font=f) for ch in text) + tracking * (len(text) - 1))


def draw_spaced(img: Image.Image, xy, text: str, f, tracking: int, fill) -> None:
    d = ImageDraw.Draw(img)
    x, y = xy
    for ch in text:
        d.text((x, y), ch, font=f, fill=fill)
        x += d.textlength(ch, font=f) + tracking


def _shadow(mask: Image.Image, colour, blur: float, strength: float) -> Image.Image:
    layer = Image.new("RGBA", mask.size, colour + (255,))
    layer.putalpha(mask.filter(ImageFilter.GaussianBlur(blur)).point(lambda v: int(v * strength)))
    return layer


def banner(W: int = 2560, H: int = 1440) -> Image.Image:
    """Title centred in the 1546x423 safe area (the strip phones show); the art fills desktop/TV."""
    src = Image.open(HERE / "banner_source.jpg").convert("RGB")
    bg = src.resize((W, int(W * src.height / src.width)), Image.LANCZOS)
    bg = bg.crop((0, (bg.height - H) // 2, W, (bg.height - H) // 2 + H))
    bg = ImageEnhance.Contrast(bg).enhance(1.04).convert("RGBA")
    band = Image.new("L", (W, H), 0)
    ImageDraw.Draw(band).ellipse((W * 0.22, 600, W * 0.78, 900), fill=120)
    shade = Image.new("RGBA", (W, H), (4, 6, 16, 255))
    shade.putalpha(band.filter(ImageFilter.GaussianBlur(80)))
    bg.alpha_composite(shade)
    probe = ImageDraw.Draw(bg)
    tf, sf = font(118, "Bold"), font(32, "Regular")
    title = "ASTRA CHRONICLES"
    tw = spaced_width(probe, title, tf, 12)
    text = Image.new("L", (W, H), 0)
    draw_spaced(text, ((W - tw) // 2, 640), title, tf, 12, 255)
    tb = text.getbbox()
    bg.alpha_composite(_shadow(text, (0, 0, 0), 14, 0.85))
    bg.alpha_composite(_shadow(text, (255, 170, 50), 26, 0.4))
    gold = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gold.paste(vgrad((W, tb[3] - tb[1]), GOLD_TOP, GOLD_BOT).convert("RGBA"), (0, tb[1]))
    gold.putalpha(text)
    bg.alpha_composite(gold)
    sub = "UNTOLD LEGENDS OF INDIAN MYTHOLOGY"
    sw = spaced_width(probe, sub, sf, 6)
    sl = Image.new("L", (W, H), 0)
    y = tb[3] + 38
    draw_spaced(sl, ((W - sw) // 2, y), sub, sf, 6, 255)
    d = ImageDraw.Draw(sl)
    d.line(((W - sw) // 2 - 130, y + 20, (W - sw) // 2 - 30, y + 20), fill=200, width=2)
    d.line(((W + sw) // 2 + 30, y + 20, (W + sw) // 2 + 130, y + 20), fill=200, width=2)
    bg.alpha_composite(_shadow(sl, (0, 0, 0), 6, 0.9))
    ink = Image.new("RGBA", (W, H), (240, 230, 205, 255))
    ink.putalpha(sl)
    bg.alpha_composite(ink)
    return bg.convert("RGB")


def profile(size: int = 800) -> Image.Image:
    return Image.open(HERE / "profile_source.jpg").convert("RGB").resize((size, size), Image.LANCZOS)


def watermark(size: int = 150) -> Image.Image:
    """The portrait in a circle (transparent corners): the subscribe button in the player."""
    w = profile(size).convert("RGBA")
    mask = Image.new("L", (size * 4, size * 4), 0)
    ImageDraw.Draw(mask).ellipse((0, 0, size * 4 - 1, size * 4 - 1), fill=255)
    w.putalpha(mask.resize((size, size), Image.LANCZOS))
    return w


if __name__ == "__main__":
    profile().save(HERE / "profile.png", optimize=True)
    banner().save(HERE / "banner.jpg", quality=92, optimize=True)
    watermark().save(HERE / "watermark.png")
    print("Wrote profile.png, banner.jpg, watermark.png in", HERE)
