"""Public-domain imagery from the NASA Image and Video Library (no API key needed)."""
import random
from pathlib import Path

import requests
from PIL import Image, ImageFilter

SEARCH_URL = "https://images-api.nasa.gov/search"
FALLBACK_QUERIES = ["galaxy", "nebula", "earth from space", "milky way", "planet"]


def _search(query: str) -> list[dict]:
    r = requests.get(SEARCH_URL, params={"q": query, "media_type": "image"}, timeout=30)
    r.raise_for_status()
    return r.json()["collection"]["items"]


def _text(item: dict) -> str:
    d = item["data"][0]
    return " ".join([d.get("title", ""), *d.get("keywords", [])]).lower()


def _best_asset(item: dict) -> str | None:
    """Pick the ~large (else ~orig) JPEG from an item's asset manifest."""
    r = requests.get(item["href"], timeout=30)
    r.raise_for_status()
    urls = [u.replace("http://", "https://") for u in r.json()]
    for suffix in ("~large.jpg", "~orig.jpg", "~medium.jpg"):
        for u in urls:
            if u.lower().endswith(suffix):
                return u
    return None


def pick_visual(query: str, work: Path, idx: int, used: set[str], seconds: float,
                width: int, height: int) -> Path:
    """Best visual for a scene: Pixabay video > matching NASA image > Pixabay photo > generic NASA image.

    Returns an .mp4 clip or a vertical-framed .jpg.
    """
    from . import pixabay

    def frame(raw: Path) -> Path:
        return make_vertical(raw, work / f"scene_{idx:02d}.jpg", width, height)

    if pixabay.enabled():
        try:
            clip = pixabay.fetch_video(query, work / f"scene_{idx:02d}.mp4", used, seconds)
            if clip:
                return clip
        except requests.RequestException:
            pass
    try:
        return frame(fetch_image(query, work / f"raw_{idx:02d}.jpg", used, strict=True))
    except RuntimeError:
        pass
    if pixabay.enabled():
        try:
            photo = pixabay.fetch_photo(query, work / f"raw_{idx:02d}.jpg", used)
            if photo:
                return frame(photo)
        except requests.RequestException:
            pass
    return frame(fetch_image(query, work / f"raw_{idx:02d}.jpg", used))


def fetch_image(query: str, dest: Path, used: set[str], strict: bool = False) -> Path:
    """Download a fresh NASA image for `query`.

    With strict=True, only images whose title/keywords match the query count; otherwise it falls
    back to generic space queries.
    """
    queries = [query] if strict else [query, *random.sample(FALLBACK_QUERIES, len(FALLBACK_QUERIES))]
    for q in queries:
        try:
            items = _search(q)
        except requests.RequestException:
            continue
        candidates = [i for i in items[:60] if i["data"][0]["nasa_id"] not in used]
        # Prefer images whose title/keywords mention every query word; keep NASA's relevance order.
        words = query.lower().split()
        matching = [i for i in candidates if all(w in _text(i) for w in words)]
        # "PIA" ids are NASA Photojournal planetary/space imagery; others are often office or event photos.
        space = [i for i in matching if i["data"][0]["nasa_id"].startswith("PIA")]
        pool = space[:8] or matching[:8] or ([] if strict else candidates[:4])
        random.shuffle(pool)
        for item in pool:
            try:
                url = _best_asset(item)
                if not url:
                    continue
                img = requests.get(url, timeout=60)
                img.raise_for_status()
                dest.write_bytes(img.content)
                with Image.open(dest) as im:
                    if min(im.size) < 600:
                        continue
                used.add(item["data"][0]["nasa_id"])
                return dest
            except (requests.RequestException, OSError, ValueError):
                continue
    raise RuntimeError(f"No usable NASA image for '{query}'")


def make_vertical(src: Path, dest: Path, width: int, height: int, overscan: float = 1.25) -> Path:
    """Fit any image into a vertical frame: sharp image centred over a blurred fill.

    Output is `overscan` x the video size so the Ken Burns zoom stays sharp.
    """
    W, H = int(width * overscan), int(height * overscan)
    with Image.open(src) as im:
        im = im.convert("RGB")
        bg = im.copy()
        scale = max(W / bg.width, H / bg.height)
        bg = bg.resize((int(bg.width * scale) + 1, int(bg.height * scale) + 1))
        left, top = (bg.width - W) // 2, (bg.height - H) // 2
        bg = bg.crop((left, top, left + W, top + H)).filter(ImageFilter.GaussianBlur(40))
        fg = im.copy()
        # Wide shots fill ~62% of the height (sides cropped); tall shots fill the frame.
        scale = min(max(W / fg.width, H * 0.62 / fg.height), H / fg.height)
        fg = fg.resize((int(fg.width * scale), int(fg.height * scale)), Image.LANCZOS)
        if fg.width > W:
            left = (fg.width - W) // 2
            fg = fg.crop((left, 0, left + W, fg.height))
        bg.paste(fg, ((W - fg.width) // 2, (H - fg.height) // 2))
        bg.save(dest, quality=92)
    return dest
