"""Andhera Files (अँधेरा फ़ाइल्स) brand: channel banner, profile photo and watermark.

    python assets/branding/hindi/make_brand_hindi.py <background_video_or_image>

Text is set with libass through FFmpeg (Pillow here has no complex-script shaping, so Devanagari would break).
The background is one frame of moody footage, graded to the channel's night look.
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import imageio_ffmpeg

HERE = Path(__file__).resolve().parent
FONTS = HERE.parent.parent / "fonts"
FF = imageio_ffmpeg.get_ffmpeg_exe()
GRADE = ("eq=contrast=1.2:saturation=0.55:gamma=0.78:brightness=-0.06,"
         "colorbalance=bs=0.12:bm=0.05:rh=0.06,vignette=angle=PI/4")
WHITE, AMBER = "&H00E8F0F4", "&H0030A0FF"  # ASS &HAABBGGRR


def ass(w: int, h: int, lines: list[str]) -> str:
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {w}
PlayResY: {h}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: T,Khand,100,{WHITE},{WHITE},&H00000000,&H96000000,-1,0,0,0,100,100,0,0,1,0,6,5,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    return head + "\n".join(f"Dialogue: 0,0:00:00.00,0:00:05.00,T,,0,0,0,,{t}" for t in lines) + "\n"


def render(bg: str, w: int, h: int, lines: list[str], out: Path, extra: str = "") -> None:
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "t.ass").write_text(ass(w, h, lines), encoding="utf-8")
        (Path(tmp) / "fonts").mkdir()
        (Path(tmp) / "fonts" / "Khand-Bold.ttf").write_bytes((FONTS / "Khand-Bold.ttf").read_bytes())
        src = ["-f", "lavfi", "-i", f"color=c=0x05070c:s={w}x{h}"] if bg == "black" else \
            ["-ss", "1", "-i", str(Path(bg).resolve())]
        vf = (f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},{GRADE},{extra}"
              f"ass=t.ass:fontsdir=fonts")
        subprocess.run([FF, "-hide_banner", "-loglevel", "error", "-y", *src, "-vf", vf, "-frames:v", "1",
                        "-q:v", "2", str(out.resolve())], cwd=tmp, check=True)


def pos(x, y, size, colour=WHITE, extra=""):
    return f"{{\\an5\\pos({x},{y})\\fs{size}\\c{colour}{extra}}}"


def main(bg: str) -> None:
    # Banner 2560x1440: everything important inside the 1546x423 centre safe area (TV/desktop/phone crops).
    render(bg, 2560, 1440, [
        pos(1280, 650, 230) + "अँधेरा " + f"{{\\c{AMBER}}}फ़ाइल्स",
        # letter-spacing (\fsp) only on the Latin text: it breaks Devanagari shaping
        pos(1280, 800, 70, extra="\\fsp12") + "ANDHERA FILES   {\\fsp0}·   भारत के असली रहस्य",
    ], HERE / "banner.jpg")
    # Profile 800x800 (shown as a circle): amber monogram on near-black, a thin ring, small FILES.
    render("black", 800, 800, [
        pos(400, 380, 430, AMBER) + "अँ",
        pos(400, 610, 80, extra="\\fsp18") + "FILES",
    ], HERE / "profile.png", extra="drawbox=x=0:y=0:w=800:h=800:color=black@0:t=fill,")
    # Watermark 150x150 (subscribe button overlay in the player)
    render("black", 150, 150, [pos(75, 70, 95, AMBER) + "अँ"], HERE / "watermark.png")
    print("Wrote banner.jpg, profile.png, watermark.png in", HERE)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "black")
