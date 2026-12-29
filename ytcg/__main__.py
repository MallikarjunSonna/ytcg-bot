"""CLI:
  python -m ytcg [--channel NAME] <command>   NAME = cosmos (default, config.yaml) or channels/NAME.yaml
  python -m ytcg auth              one-time YouTube login (pick the channel's Google/brand account)
  python -m ytcg make              make one Short (no upload)
  python -m ytcg run [--count N]   make N Shorts and upload them (daily job)
  python -m ytcg requeue           delete the Shorts scheduled but not yet public and make them again
                                   (e.g. after a visual upgrade); long videos are never touched
  python -m ytcg channel           apply channel description/keywords/language/country from config
  python -m ytcg long [--no-upload]  make the weekly 4K long-form video and schedule it (Saturday, US Eastern)
"""
import argparse
import logging
import sys
import traceback

from .config import ROOT, load_config
from .pipeline import make_short, upload_record
from .store import DBLogHandler, db_url


def main() -> int:
    parser = argparse.ArgumentParser(prog="ytcg")
    parser.add_argument("--channel", default=None, help="channel overlay in channels/<name>.yaml (default: cosmos)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("auth")
    mk = sub.add_parser("make")
    mk.add_argument("--preview", action="store_true", help="do not save it in history (true-story channels)")
    sub.add_parser("channel")
    lng = sub.add_parser("long")
    lng.add_argument("--no-upload", action="store_true")
    lng.add_argument("--now", action="store_true", help="publish immediately (make-up for a missed slot)")
    lng.add_argument("--date", default=None, help="YYYY-MM-DD: go public that day at long.publish_time (US Eastern)")
    run = sub.add_parser("run")
    run.add_argument("--count", type=int, default=None)
    run.add_argument("--now", action="store_true", help="publish immediately instead of scheduling")
    run.add_argument("--top-up", action="store_true",
                     help="only make enough Shorts to keep `count` scheduled ahead (safe to run many times a day)")
    sub.add_parser("requeue")
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):  # Hindi titles/logs on a Windows (cp1252) console
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    cfg = load_config(channel=args.channel)
    if db_url():
        logging.basicConfig(level=logging.INFO, handlers=[DBLogHandler()])  # logs table in Postgres
    else:
        (ROOT / "logs").mkdir(exist_ok=True)
        logging.basicConfig(filename=ROOT / "logs" / "ytcg.log", level=logging.INFO,
                            format="%(asctime)s %(message)s")

    tag = "" if cfg["channel"]["id"] == "cosmos" else f"[{cfg['channel']['id']}] "

    def log(msg: str) -> None:
        print(msg, flush=True)
        logging.info(tag + msg)

    if args.cmd == "auth":
        from .upload import authorize
        cfg["upload"]["allow_partial_scopes"] = False  # `auth` always ends with every scope granted
        authorize(cfg)
        log("YouTube authorized; token saved.")
        return 0
    if args.cmd == "channel":
        from .upload import setup_channel
        info = setup_channel(cfg)
        log(f"Channel settings + banner applied to '{info['title']}' ({info['id']}); playlist {info['playlist']}.")
        return 0
    if args.cmd == "long":
        if not cfg.get("long", {}).get("enabled", True):
            log("Long-form is not enabled for this channel yet.")
            return 0
        from .longform import make_long, upload_long
        for attempt in range(2):
            try:
                record = make_long(cfg, log)
                break
            except Exception:
                log(f"Long-form attempt {attempt + 1} failed:\n{traceback.format_exc()}")
        else:
            return 1
        if cfg["upload"]["enabled"] and not args.no_upload:
            try:
                upload_long(cfg, record, log, now=args.now, on_date=args.date)
            except Exception:
                log(f"Long-form upload failed:\n{traceback.format_exc()}")
                return 1
        return 0
    images_out = []  # set once the free AI image allowance is gone: later Shorts in this run stop at once

    def make_with_retries():
        from .agents import CriticRejected
        from .imagegen import QuotaExhausted
        vis = cfg.get("visuals") or {}
        needs_ai = vis.get("source") == "ai" and vis.get("quota_fallback") != "stock"
        if needs_ai and not images_out:
            from .imagegen import enabled, quota_left
            if enabled() and not quota_left():
                images_out.append(True)
        if images_out:
            log("Free AI image allowance (Cloudflare, 10,000/day for both channels) is used up; skipping this "
                "Short without spending the script quota. A later scheduled run fills the slot.")
            return None
        best = None  # best fact-checked script the Critic turned down: the channel never misses a day
        for attempt in range(3):
            try:
                return make_short(cfg, log)
            except QuotaExhausted:
                images_out.append(True)
                log("Free AI image allowance used up mid-run; stopping (a later run fills the slot).")
                return None
            except CriticRejected as e:
                log(f"Attempt {attempt + 1}: {e}")
                if best is None or e.score > best.score:
                    best = e
            except Exception:
                log(f"Attempt {attempt + 1} failed (trying a new topic):\n{traceback.format_exc()}")
        if best is not None:
            log(f"No topic cleared the Critic; using the best fact-checked script (avg {best.score:.1f}): "
                f"{best.script['title']}")
            try:
                return make_short(cfg, log, script=best.script)
            except QuotaExhausted:
                images_out.append(True)
                log("Free AI image allowance used up; stopping (a later run fills the slot).")
            except Exception:
                log(f"Fallback failed:\n{traceback.format_exc()}")
        return None

    if args.cmd == "make":
        cfg["_preview"] = args.preview
        return 0 if make_with_retries() else 1

    if args.cmd == "requeue":
        from .upload import unschedule
        count = unschedule(cfg, log)
        if count == 0:
            log("Requeue: no scheduled Shorts to remake.")
            return 0
        args.top_up, args.now = False, False
    else:
        count = args.count or cfg["channel"]["shorts_per_day"]
    catch_up = 0  # Shorts to publish immediately because their slot already passed empty
    if args.top_up:
        # GitHub's cron is best-effort (runs get delayed or dropped), so the workflow fires several times
        # a day. Each run only fills the gap: Shorts already scheduled for the future count toward today.
        from datetime import datetime, timezone
        from .store import load_history
        now = datetime.now(timezone.utc)
        upcoming = [h for h in load_history(cfg)
                    if h.get("kind", "short") == "short" and h.get("video_id") and h.get("publish_at")
                    and datetime.fromisoformat(str(h["publish_at"])) > now]
        count = max(count, int(cfg["channel"].get("days_ahead", 0)) * cfg["channel"]["shorts_per_day"])
        log(f"Top-up: {len(upcoming)} Short(s) already scheduled ahead, target {count}.")
        count = max(0, count - len(upcoming))
        from .upload import missed_slots
        missed = missed_slots(cfg, load_history(cfg))
        if missed:  # a slot passed empty (failed or late runs): fill it now, then keep the schedule
            catch_up = min(2, len(missed))
            log(f"Catch-up: {len(missed)} slot(s) passed without a Short "
                f"({', '.join(f'{m:%a %H:%M %Z}' for m in missed)}); publishing {catch_up} right away.")
        if count == 0 and not catch_up:
            log("Nothing to do; today's Shorts are already scheduled.")
            return 0
        count += catch_up
    try:  # learn from how this channel's past uploads performed before making new ones
        from . import learn
        from .store import load_history as _lh
        ins = learn.refresh(cfg, _lh(cfg), log)
        cfg["_insights"], cfg["_format_weights"] = ins.get("lessons", ""), ins.get("format_weights", {})
    except Exception as e:
        log(f"    [Learn] skipped ({str(e)[:120]})")
    failures = 0
    for n in range(count):
        log(f"=== Short {n + 1}/{count} ===")
        record = make_with_retries()
        if record is None:
            failures += 1
            continue
        if cfg["upload"]["enabled"]:
            try:
                upload_record(cfg, record, log, now=args.now or n < catch_up)
            except Exception:
                # The video is kept in output/ and history; it can be uploaded on a later run.
                log(f"Upload failed:\n{traceback.format_exc()}")
                failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
