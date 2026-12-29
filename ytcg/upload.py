"""Upload to YouTube with the Data API v3 (OAuth, refresh token stored for unattended runs)."""
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

from .config import resolve

SCOPES = ["https://www.googleapis.com/auth/youtube.upload",
          "https://www.googleapis.com/auth/youtube"]  # manage channel settings and video privacy


def authorize(cfg: dict) -> Credentials:
    """One-time browser login; afterwards the saved refresh token is reused silently."""
    up = cfg["upload"]
    token_path = resolve(up["token_file"])
    creds = None
    if token_path.exists():
        # Keep the scopes stored in the token (the cloud token is upload-only; asking for more fails refresh).
        creds = Credentials.from_authorized_user_file(str(token_path))
    if creds and not set(SCOPES) <= set(creds.scopes or []) and not up.get("allow_partial_scopes", True):
        creds = None
    if creds and creds.expired and creds.refresh_token:
        creds.refresh(Request())
    elif not creds or not creds.valid:
        flow = InstalledAppFlow.from_client_secrets_file(str(resolve(up["client_secret"])), SCOPES)
        creds = flow.run_local_server(port=0, prompt="consent", access_type="offline")
    token_path.parent.mkdir(parents=True, exist_ok=True)
    token_path.write_text(creds.to_json(), encoding="utf-8")
    return creds


def _instants(taken: set[str]) -> set[datetime]:
    """Taken slots as moments in time: the DB returns UTC ("...17:00+00:00") while slots are built in the
    channel's zone ("...12:00-05:00"); comparing the strings missed that they're the same minute."""
    out = set()
    for t in taken:
        try:
            out.add(datetime.fromisoformat(str(t)))
        except ValueError:
            pass
    return out


def next_slot(cfg: dict, taken: set[str]) -> datetime:
    """Next free publish slot (US Eastern by default) at least 30 minutes from now."""
    up = cfg["upload"]
    taken = _instants(taken)
    tz = ZoneInfo(up["schedule_timezone"])
    now = datetime.now(tz) + timedelta(minutes=30)
    for day in range(0, 14):
        date = (now + timedelta(days=day)).date()
        for hhmm in up["publish_times"]:
            h, m = map(int, hhmm.split(":"))
            slot = datetime(date.year, date.month, date.day, h, m, tzinfo=tz)
            if slot > now and slot not in taken:
                return slot
    raise RuntimeError("No free publish slot in the next 14 days")


def missed_slots(cfg: dict, history: list[dict], hours: float = 12) -> list[datetime]:
    """Publish slots of the last `hours` that passed with no Short going public near them (within 90 min).

    A run that comes after such a slot publishes a Short at once instead of leaving the gap (never miss a day).
    """
    up = cfg["upload"]
    tz = ZoneInfo(up["schedule_timezone"])
    now = datetime.now(tz)
    published = _instants({str(h["publish_at"]) for h in history
                           if h.get("kind", "short") == "short" and h.get("video_id") and h.get("publish_at")})
    out = []
    for day in (1, 0):
        date = (now - timedelta(days=day)).date()
        for hhmm in up["publish_times"]:
            hr, mi = map(int, hhmm.split(":"))
            slot = datetime(date.year, date.month, date.day, hr, mi, tzinfo=tz)
            filled = any(abs((p - slot).total_seconds()) <= 5400 for p in published)
            if now - timedelta(hours=hours) < slot < now and not filled:
                out.append(slot)
    return out


def next_weekly_slot(cfg: dict, taken: set[str]) -> datetime:
    """Next free long-form slot: `long.publish_weekday` (0=Mon; one day or a list) at `long.publish_time`."""
    lf, up = cfg["long"], cfg["upload"]
    taken = _instants(taken)
    tz = ZoneInfo(up["schedule_timezone"])
    now = datetime.now(tz) + timedelta(minutes=60)
    h, m = map(int, lf["publish_time"].split(":"))
    days = lf["publish_weekday"] if isinstance(lf["publish_weekday"], list) else [lf["publish_weekday"]]
    for day in range(0, 35):
        date = (now + timedelta(days=day)).date()
        slot = datetime(date.year, date.month, date.day, h, m, tzinfo=tz)
        if slot.weekday() in days and slot > now and slot not in taken:
            return slot
    raise RuntimeError("No free long-form slot in the next 5 weeks")


def check_channel(cfg: dict, youtube) -> None:
    """Never post to the wrong channel: the login must belong to channel.youtube_id."""
    want = cfg["channel"].get("youtube_id")
    try:
        got = {c["id"] for c in youtube.channels().list(part="id", mine=True).execute().get("items", [])}
    except Exception as e:  # an upload-only login cannot read its own id
        print(f"    (channel not verified: {str(e)[:120]})")
        return
    if want and got and want not in got:
        raise RuntimeError(f"This YouTube login belongs to {got}, not to {cfg['channel']['name']} ({want}); nothing uploaded")


def upload(cfg: dict, video_path, meta: dict, publish_at: datetime | None,
           playlist: dict | None = None, thumbnail=None) -> str:
    up = cfg["upload"]
    youtube = build("youtube", "v3", credentials=authorize(cfg), cache_discovery=False)
    check_channel(cfg, youtube)
    status = {
        "privacyStatus": up["privacy"],
        "selfDeclaredMadeForKids": False,
        "containsSyntheticMedia": bool(up.get("contains_synthetic_media", False)),
    }
    if publish_at and up["privacy"] == "public":
        # Scheduled publishing: upload as private, YouTube flips it public at publishAt.
        status["privacyStatus"] = "private"
        status["publishAt"] = publish_at.astimezone(ZoneInfo("UTC")).strftime("%Y-%m-%dT%H:%M:%SZ")
    body = {
        "snippet": {
            "title": meta["title"][:95],
            "description": meta["description"],
            "tags": meta["tags"],
            "categoryId": up["category_id"],
            "defaultLanguage": up.get("language", "en"),
            "defaultAudioLanguage": up.get("language", "en"),
        },
        "status": status,
    }
    media = MediaFileUpload(str(video_path), mimetype="video/mp4", resumable=True, chunksize=8 << 20)
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    response = None
    while response is None:
        _, response = request.next_chunk()
    if thumbnail:
        try:  # custom thumbnails need a phone-verified channel (youtube.com/verify)
            youtube.thumbnails().set(videoId=response["id"],
                                     media_body=MediaFileUpload(str(thumbnail), mimetype="image/jpeg")).execute()
        except Exception as e:
            print(f"    (thumbnail not set: {str(e)[:160]})")
    try:  # needs the full "youtube" scope; an upload-only token just skips this
        youtube.playlistItems().insert(part="snippet", body={"snippet": {
            "playlistId": ensure_playlist(cfg, youtube, playlist),
            "resourceId": {"kind": "youtube#video", "videoId": response["id"]}}}).execute()
    except Exception as e:
        print(f"    (not added to playlist: {str(e)[:120]})")
    return response["id"]


def _youtube(cfg: dict):
    return build("youtube", "v3", credentials=authorize(cfg), cache_discovery=False)


def ensure_playlist(cfg: dict, youtube=None, pl: dict | None = None) -> str:
    """Id of a channel playlist (default: the Shorts playlist), created on first use."""
    youtube = youtube or _youtube(cfg)
    pl = pl or cfg["channel"]["playlist"]
    for item in youtube.playlists().list(part="snippet", mine=True, maxResults=50).execute().get("items", []):
        if item["snippet"]["title"] == pl["title"]:
            return item["id"]
    return youtube.playlists().insert(part="snippet,status", body={
        "snippet": {"title": pl["title"], "description": pl["description"],
                    "defaultLanguage": cfg["upload"].get("language", "en")},
        "status": {"privacyStatus": "public"},
    }).execute()["id"]


def setup_channel(cfg: dict) -> dict:
    """Apply channel settings from config.yaml: description, keywords, language, country, banner, playlist."""
    ch = cfg["channel"]
    youtube = _youtube(cfg)
    me = youtube.channels().list(part="brandingSettings,snippet", mine=True).execute()["items"][0]
    branding = me.get("brandingSettings", {})
    branding.setdefault("channel", {}).update({
        "description": ch["description"].strip(),
        "keywords": " ".join(f'"{k}"' if " " in k else k for k in ch["keywords"]),
        "defaultLanguage": cfg["upload"].get("language", "en"),
        "country": ch["country"],
    })
    banner = resolve(ch.get("banner", ""))
    if banner.is_file():
        url = youtube.channelBanners().insert(
            media_body=MediaFileUpload(str(banner), mimetype="image/jpeg")).execute()["url"]
        branding.setdefault("image", {})["bannerExternalUrl"] = url
    youtube.channels().update(part="brandingSettings",
                              body={"id": me["id"], "brandingSettings": branding}).execute()
    mark = resolve(ch.get("watermark", ""))
    if ch.get("watermark") and mark.is_file():  # the subscribe button in the corner of the player (whole video)
        set_watermark(cfg, me["id"], mark)
    return {"id": me["id"], "title": me["snippet"]["title"], "playlist": ensure_playlist(cfg, youtube)}


def set_watermark(cfg: dict, channel_id: str, png) -> None:
    """watermarks.set answers 204 with no body, which the client library fails to decode; send it directly."""
    import json
    import uuid

    from google.auth.transport.requests import AuthorizedSession

    meta = {"timing": {"type": "offsetFromStart", "offsetMs": 0},
            "position": {"type": "corner", "cornerPosition": "topRight"}}
    b = uuid.uuid4().hex
    nl = "\r\n"
    body = (f"--{b}{nl}Content-Type: application/json; charset=UTF-8{nl}{nl}{json.dumps(meta)}{nl}"
            f"--{b}{nl}Content-Type: image/png{nl}{nl}").encode() + png.read_bytes() + f"{nl}--{b}--".encode()
    r = AuthorizedSession(authorize(cfg)).post(
        "https://www.googleapis.com/upload/youtube/v3/watermarks/set",
        params={"channelId": channel_id, "uploadType": "multipart"}, data=body,
        headers={"Content-Type": f"multipart/related; boundary={b}"})
    if r.status_code not in (200, 204):
        raise RuntimeError(f"watermark not set: HTTP {r.status_code} {r.text[:300]}")


def make_public(cfg: dict, video_ids: list[str]) -> None:
    youtube = build("youtube", "v3", credentials=authorize(cfg), cache_discovery=False)
    for vid in video_ids:
        youtube.videos().update(part="status", body={"id": vid, "status": {
            "privacyStatus": "public", "selfDeclaredMadeForKids": False}}).execute()


def unschedule(cfg: dict, log=print) -> int:
    """Delete this channel's Shorts that are scheduled but not public yet, so they can be made again.

    Only videos YouTube confirms as deleted leave the history (no duplicates if the token can't delete).
    Long videos are never touched. Returns how many Shorts were removed.
    """
    from datetime import datetime, timezone
    from googleapiclient.errors import HttpError
    from .store import delete_records, load_history
    now = datetime.now(timezone.utc)
    queued = [h for h in load_history(cfg)
              if h.get("kind", "short") == "short" and h.get("video_id") and h.get("publish_at")
              and datetime.fromisoformat(str(h["publish_at"])) > now]
    if not queued:
        return 0
    youtube = _youtube(cfg)
    gone = []
    for h in queued:
        try:
            st = youtube.videos().list(part="status", id=h["video_id"]).execute().get("items", [])
            if st and st[0]["status"]["privacyStatus"] == "public":
                log(f"    keep (already public): {h['title']}")
                continue
            if st:
                youtube.videos().delete(id=h["video_id"]).execute()
            gone.append(h)
            log(f"    deleted scheduled Short {h['video_id']} ({h['publish_at']}): {h['title']}")
        except HttpError as e:
            log(f"    could not delete {h['video_id']} ({str(e)[:160]}); kept as is")
    delete_records(cfg, gone)
    log(f"Requeue: {len(gone)} of {len(queued)} scheduled Short(s) removed; making them again.")
    return len(gone)
