"""Learning from the channel's own results: every run reads how past uploads performed and steers the next ones.

1. Pulls public stats (views, likes, comments) for every uploaded video of this channel (YouTube Data API, free).
2. Scores each video fairly across ages: engagement-weighted views per day since publishing (capped at 7 days, so a
   new video isn't punished and an old one isn't rewarded just for being old).
3. Gives the agents what worked:
   - the Planner sees the best and worst titles with their numbers and the formats ranked, and is told to copy
     the winning patterns (topic type, title shape, stakes) and avoid the losing ones;
   - pick_format() favours formats that perform better, while still rotating so every format keeps being tested.

Saved in data/insights-<channel>.json (committed by the workflows), so the learning survives between cloud runs.
Needs nothing beyond the channel's existing login; if stats can't be read, the bot simply runs without them.
"""
import json
from datetime import datetime, timezone

from .config import ROOT

MIN_AGE_H = 36        # a video's first day and a half is too noisy to judge
MIN_SCORED = 4        # below this, there is nothing to learn yet


def _path(cfg):
    return ROOT / "data" / f"insights-{cfg['channel']['id']}.json"


def load(cfg) -> dict:
    p = _path(cfg)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"videos": {}}


def _score(s: dict, age_days: float) -> float:
    engaged = s.get("views", 0) + 20 * s.get("likes", 0) + 60 * s.get("comments", 0)
    return engaged / max(1.0, min(age_days, 7.0))


def refresh(cfg, history: list[dict], log=print) -> dict:
    """Fetch fresh stats for this channel's uploads and rebuild the lessons. Never raises."""
    data = load(cfg)
    now = datetime.now(timezone.utc)
    vids = {}
    for h in history:
        if not h.get("video_id"):
            continue
        published = h.get("publish_at") or h.get("created")
        try:
            t = datetime.fromisoformat(str(published))
            t = t if t.tzinfo else t.replace(tzinfo=timezone.utc)
        except ValueError:
            continue
        age_h = (now - t).total_seconds() / 3600
        if age_h >= MIN_AGE_H:
            vids[h["video_id"]] = (h, age_h / 24)
    if vids:
        try:
            from .upload import _youtube
            yt = _youtube(cfg)
            ids = list(vids)
            for i in range(0, len(ids), 50):
                resp = yt.videos().list(part="statistics", id=",".join(ids[i:i + 50])).execute()
                for item in resp.get("items", []):
                    st = item.get("statistics", {})
                    h, age = vids[item["id"]]
                    stats = {k: int(st.get(f"{k[:-1]}Count", 0) or 0) for k in ("views", "likes", "comments")}
                    data["videos"][item["id"]] = {
                        "title": h.get("title"), "kind": h.get("kind", "short"),
                        "format": (h.get("script") or {}).get("format"), **stats,
                        "age_days": round(age, 1), "score": round(_score(stats, age), 1),
                        "checked": now.isoformat(timespec="minutes")}
        except Exception as e:  # e.g. an upload-only login: fall back to the public feed (latest 15 videos)
            log(f"    [Learn] API stats unavailable ({str(e)[:80]}); using the public channel feed")
            _from_feed(cfg, vids, data, now, log)
    data["lessons"], data["format_weights"] = _lessons(data["videos"])
    p = _path(cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    shorts = [v for v in data["videos"].values() if v.get("kind", "short") == "short"]
    log(f"    [Learn] {len(shorts)} Short(s) with stats" + (": lessons active" if data["lessons"] else
                                                          f" (lessons start at {MIN_SCORED})"))
    return data


def _from_feed(cfg, vids: dict, data: dict, now, log) -> None:
    import re
    import requests
    cid = cfg["channel"].get("youtube_id")
    if not cid:
        return
    try:
        r = requests.get("https://www.youtube.com/feeds/videos.xml", params={"channel_id": cid}, timeout=30)
        r.encoding = "utf-8"
        xml = r.text
    except Exception as e:
        log(f"    [Learn] feed unavailable ({str(e)[:80]})")
        return
    for entry in xml.split("<entry>")[1:]:
        vid = re.search(r"<yt:videoId>([^<]+)", entry)
        views = re.search(r'<media:statistics views="(\d+)"', entry)
        likes = re.search(r'<media:starRating count="(\d+)"', entry)
        if vid and views and vid.group(1) in vids:
            h, age = vids[vid.group(1)]
            stats = {"views": int(views.group(1)), "likes": int(likes.group(1)) if likes else 0, "comments": 0}
            data["videos"][vid.group(1)] = {
                "title": h.get("title"), "kind": h.get("kind", "short"),
                "format": (h.get("script") or {}).get("format"), **stats, "age_days": round(age, 1),
                "score": round(_score(stats, age), 1), "checked": now.isoformat(timespec="minutes")}


def _lessons(videos: dict) -> tuple[str, dict]:
    shorts = sorted((v for v in videos.values() if v.get("kind", "short") == "short"),
                    key=lambda v: v["score"], reverse=True)
    if len(shorts) < MIN_SCORED:
        return "", {}
    avg = sum(v["score"] for v in shorts) / len(shorts)
    k = max(2, min(5, len(shorts) // 4))
    fmt = {}
    for v in shorts:
        if v.get("format"):
            fmt.setdefault(v["format"], []).append(v["score"])
    weights = {f: round(max(0.5, min(2.0, (sum(s) / len(s)) / avg)), 2) for f, s in fmt.items() if avg > 0}
    line = lambda v: f'- "{v["title"]}" ({v.get("format") or "?"}): {v["views"]} views, {v["likes"]} likes, ' \
                     f'{v["comments"]} comments in {v["age_days"]} days'
    ranked = sorted(weights.items(), key=lambda x: x[1], reverse=True)
    text = ("AUDIENCE DATA from this channel's own uploads (learn from it; it beats any guess):\n"
            "Best performers:\n" + "\n".join(line(v) for v in shorts[:k]) +
            "\nWeakest:\n" + "\n".join(line(v) for v in shorts[-k:]) +
            ("\nFormats by performance (1.0 = channel average): " +
             ", ".join(f"{f} {w}" for f, w in ranked) if ranked else "") +
            "\nWork out what the best ones share (kind of topic or character, stakes, twist, title shape, first words) and"
            " what the weakest share, then plan this video like the best ones without copying their topic.")
    return text, weights
