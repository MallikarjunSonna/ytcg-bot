# YTCG — automated YouTube Shorts

An AI agent that writes, narrates, edits and uploads 2 Shorts a day plus one 8-10 minute 4K video a week on one concept:
**Science & Space What-Ifs**. It uses only free, open-source tools.

| Step | Tool |
|---|---|
| Script | LangGraph multi-agent team: Planner → Researcher (Wikipedia) → Writer → Fact-Checker ⇄ Editor ([ytcg/agents.py](ytcg/agents.py)) |
| AI models | Open-weight models on Groq's free tier (`gpt-oss-120b`, `gpt-oss-20b`, `qwen3.8-27b`), with local Ollama `qwen2.5:3b` as a fallback |
| Voice | Kokoro TTS (open source, runs on CPU) |
| Visuals | Full-screen 4K stock video from Pixabay (free key), colour-graded with crossfades |
| Captions + video | FFmpeg (bundled via `imageio-ffmpeg`), rendered at 2160x3840 (4K vertical) |
| Storage | Hosted PostgreSQL on Neon (history, scripts, logs) via `DATABASE_URL`; else `data/history.json` |
| Upload | YouTube Data API v3 |

## Weekly long video
`python -m ytcg long` (or the **Weekly Long Video** workflow, Fridays 06:00 UTC) makes an 8-10 minute 4K (3840x2160)
documentary: Planner -> Researcher (4-5 Wikipedia articles) -> Outliner (6 chapters) -> per-chapter Writer and
Fact-Checker/Editor -> narration -> 4K footage per scene -> chapter segments with crossfades and fades between
chapters -> thumbnail + YouTube chapters in the description. It's scheduled to go public Saturday 11:00 US Eastern
and added to the "What If? Deep Dives" playlist. Custom thumbnails need a phone-verified channel (youtube.com/verify).

## Docker (recommended locally)
Needs Docker Desktop. Data goes to the hosted PostgreSQL (Neon) in `DATABASE_URL` in `.env`.
```powershell
docker compose build                  # after code changes
docker compose run --rm ytcg run      # make + upload today's Shorts
docker compose run --rm ytcg make     # make one Short, no upload
```

## Commands (without Docker)
```powershell
.\.venv\Scripts\python -m ytcg make         # make one Short locally (no upload)
.\.venv\Scripts\python -m ytcg auth         # one-time YouTube login
.\.venv\Scripts\python -m ytcg run          # make + upload today's Shorts
```
Work files go to `output/` and are deleted after a successful upload. With `DATABASE_URL` set (in `.env`), history,
scripts and logs are stored in PostgreSQL (tables `shorts` and `logs`); the cloud run's `data/history.json` is merged
in automatically on every local run. Without it, history goes to `data/history.json` and the log to `logs/ytcg.log`.

## One-time YouTube setup
1. Go to https://console.cloud.google.com and create a project.
2. Under **APIs & Services → Library**, enable **YouTube Data API v3**.
3. Under **OAuth consent screen**, choose External, fill in the app name and your email, and add yourself as a test user.
   Then click **Publish app** so the status is **In production**. While the app is in Testing, the login expires every 7 days and uploads stop.
4. Under **Credentials → Create credentials → OAuth client ID → Desktop app**, download the JSON and save it as `secrets/client_secret.json`.
5. Run `python -m ytcg auth` and sign in with the channel's Google account. The token is saved to `secrets/token.json`.

## Deployment (GitHub Actions, free)
[.github/workflows/daily-shorts.yml](.github/workflows/daily-shorts.yml) runs every day at 05:30 UTC on GitHub's
servers, so the laptop doesn't need to be on. It makes and uploads the Shorts, then commits `data/history.json` so
topics never repeat. Videos and logs are kept as run artifacts for 3 days.

Repository secrets (Settings → Secrets and variables → Actions):

| Secret | Value |
|---|---|
| `GROQ_API_KEY` | from `.env` |
| `PIXABAY_API_KEY` | from `.env` |
| `YT_CLIENT_SECRET` | full contents of `secrets/client_secret.json` |
| `YT_TOKEN` | full contents of `secrets/token.json` |
| `DATABASE_URL` | Neon connection string (same as in `.env`) |

To run it immediately, open the Actions tab → **Daily Shorts** → **Run workflow**.

## Going fully hands-off
- `config.yaml → upload.privacy` starts as `private` so you can review quality first.
  When you change it to `public`, each Short is scheduled to go live at the next slot in `publish_times` (US Eastern).
- `run_daily.ps1` is the daily job. It is registered with Windows Task Scheduler and runs whenever the laptop is on.

## More channels: Andhera Files (Hindi mysteries)

Each extra channel is an overlay on `config.yaml` in `channels/<name>.yaml`, run with `--channel <name>`.
Records share the Postgres table, tagged by a `channel` column (the English channel is `cosmos`).

- `channels/hindi.yaml`: concept, 8 story formats (incl. two-part cliffhanger series), Hindi rules, voice, night grade,
  footage filter, IST schedule. `channels/hindi_topics.yaml`: 190+ Indian mysteries with verified Wikipedia sources.
  `channels/hindi_research.md`: the market/format/policy research behind the choices.
- Writers' room (`ytcg/prompts_hi.py`): beat sheet -> English draft -> Fact-Checker <-> Editor -> Story Editor ->
  **Hindi Adapter** (transcreation into spoken Hindi) -> Critic (judges the Hindi). Open models write and fact-check
  far better in English; the Adapter only re-voices approved lines.
- Sound: `ytcg/ambience.py` generates a unique drone/wind/boom bed per video, ducked under the narrator.
- Numbers show as digits in captions; `ytcg/hindi_numbers.py` spells them out for the narrator.

```
python -m ytcg --channel hindi auth      # log in with the Hindi channel's Google/brand account -> secrets/token.hindi.json
python -m ytcg --channel hindi channel   # description, keywords, language hi, banner
python -m ytcg --channel hindi make      # one Short, no upload
python -m ytcg --channel hindi run       # daily job (GitHub: .github/workflows/hindi-shorts.yml)
```
GitHub secrets for the workflow: `YT_TOKEN_HINDI` (contents of secrets/token.hindi.json), optionally
`GROQ_API_KEY_HINDI` (a separate free Groq key so the two channels don't share one quota).
Branding: `python assets/branding/hindi/make_brand_hindi.py <moody clip>` -> banner/profile/watermark.
