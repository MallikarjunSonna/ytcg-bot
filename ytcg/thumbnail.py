"""YouTube thumbnail (1280x720) from a frame of the finished video + bold headline + logo."""
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from .config import resolve
from .render import FFMPEG

GOLD, WHITE = (255, 229, 0), (255, 255, 255)


def _wrap(words: list[str], font, max_w: int, draw) -> list[list[str]]:
    lines, cur = [], []
    for w in words:
        if cur and draw.textlength(" ".join(cur + [w]), font=font) > max_w:
            lines.append(cur)
            cur = []
        cur.append(w)
    return lines + ([cur] if cur else [])


def make_thumbnail(video: Path, text: str, out: Path, at: float = 6.0,
                   logo: str = "assets/branding/logo.png") -> Path:
    W, H = 1280, 720
    frame = out.with_suffix(".frame.png")
    subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{at:.2f}", "-i", str(video),
                    "-frames:v", "1", str(frame)], check=True, capture_output=True)
    img = Image.open(frame).convert("RGB").resize((W, H), Image.LANCZOS)
    frame.unlink(missing_ok=True)
    img = ImageEnhance.Contrast(ImageEnhance.Color(img).enhance(1.3)).enhance(1.12).convert("RGBA")

    # Dark gradient on the left 60% so the headline pops on any footage.
    grad = Image.linear_gradient("L").rotate(-90).resize((W, H))  # 255 on the left -> 0 on the right
    shade = Image.new("RGBA", (W, H), (0, 0, 10, 255))
    shade.putalpha(grad.point(lambda v: int(max(0, v - 60) * 0.95)))
    img.alpha_composite(shade)

    font_path = str(resolve("assets/fonts/Anton-Regular.ttf"))
    words = text.upper().split()
    d = ImageDraw.Draw(img)
    for size in range(170, 70, -6):  # biggest size that fits in 3 lines on the left 62%
        font = ImageFont.truetype(font_path, size)
        lines = _wrap(words, font, int(W * 0.62), d)
        if len(lines) <= 3:
            break
    line_h = int(size * 1.08)
    y = (H - line_h * len(lines)) // 2
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ld = ImageDraw.Draw(layer)
    for li, line in enumerate(lines):
        x = 60
        for wi, word in enumerate(line):
            last = li == len(lines) - 1 and wi == len(line) - 1
            ld.text((x, y), word, font=font, fill=(GOLD if last else WHITE) + (255,),
                    stroke_width=max(4, size // 22), stroke_fill=(0, 0, 0, 255))
            x += d.textlength(word + " ", font=font)
        y += line_h
    shadow = layer.filter(ImageFilter.GaussianBlur(10))
    img.alpha_composite(Image.eval(shadow, lambda v: v // 2), (6, 8))
    img.alpha_composite(layer)

    logo_path = resolve(logo)
    if logo_path.exists():
        logo = Image.open(logo_path).convert("RGBA").resize((170, 170), Image.LANCZOS)
        img.alpha_composite(logo, (W - 190, H - 190))
    img.convert("RGB").save(out, quality=92, optimize=True)
    return out
