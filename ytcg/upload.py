"""Upload to YouTube with the Data API v3 (OAuth, refresh token stored for unattended runs)."""
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

from .config import resolve

SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]


def authorize(cfg: dict) -> Credentials:
    """One-time browser login; afterwards the saved refresh token is reused silently."""
    up = cfg["upload"]
    token_path = resolve(up["token_file"])
    creds = None
    if token_path.exists():
        creds = Credentials.from_authorized_user_file(str(token_path), SCOPES)
    if creds and creds.expired and creds.refresh_token:
        creds.refresh(Request())
    elif not creds or not creds.valid:
        flow = InstalledAppFlow.from_client_secrets_file(str(resolve(up["client_secret"])), SCOPES)
        creds = flow.run_local_server(port=0, prompt="consent", access_type="offline")
    token_path.parent.mkdir(parents=True, exist_ok=True)
    token_path.write_text(creds.to_json(), encoding="utf-8")
    return creds


def next_slot(cfg: dict, taken: set[str]) -> datetime:
    """Next free publish slot (US Eastern by default) at least 30 minutes from now."""
    up = cfg["upload"]
    tz = ZoneInfo(up["schedule_timezone"])
    now = datetime.now(tz) + timedelta(minutes=30)
    for day in range(0, 14):
        date = (now + timedelta(days=day)).date()
        for hhmm in up["publish_times"]:
            h, m = map(int, hhmm.split(":"))
            slot = datetime(date.year, date.month, date.day, h, m, tzinfo=tz)
            if slot > now and slot.isoformat() not in taken:
                return slot
    raise RuntimeError("No free publish slot in the next 14 days")


def upload(cfg: dict, video_path, meta: dict, publish_at: datetime | None) -> str:
    up = cfg["upload"]
    youtube = build("youtube", "v3", credentials=authorize(cfg), cache_discovery=False)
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
            "defaultLanguage": "en",
            "defaultAudioLanguage": "en",
        },
        "status": status,
    }
    media = MediaFileUpload(str(video_path), mimetype="video/mp4", resumable=True, chunksize=8 << 20)
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    response = None
    while response is None:
        _, response = request.next_chunk()
    return response["id"]
