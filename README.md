# YTCG — automated YouTube Shorts

An AI agent that writes, narrates, edits and uploads 2 Shorts a day on one concept:
**Science & Space What-Ifs**. It uses only free, open-source tools.

| Step | Tool |
|---|---|
| Script | LangGraph multi-agent team: Planner → Researcher (Wikipedia) → Writer → Fact-Checker ⇄ Editor ([ytcg/agents.py](ytcg/agents.py)) |
| AI models | Open-weight models on Groq's free tier (`gpt-oss-120b`, `gpt-oss-20b`, `qwen3.8-27b`), with local Ollama `qwen2.5:3b` as a fallback |
| Voice | Kokoro TTS (open source, runs on CPU) |
| Visuals | NASA Image and Video Library (public domain, no key) |
| Captions + video | FFmpeg (bundled via `imageio-ffmpeg`) |
| Upload | YouTube Data API v3 |

## Commands
```powershell
.\.venv\Scripts\python -m ytcg make         # make one Short locally (no upload)
.\.venv\Scripts\python -m ytcg auth         # one-time YouTube login
.\.venv\Scripts\python -m ytcg run          # make + upload today's Shorts
```
Videos are saved to `output/`, and the run log to `logs/ytcg.log`. `data/history.json` tracks past topics and images so nothing repeats.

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

To run it immediately, open the Actions tab → **Daily Shorts** → **Run workflow**.

## Going fully hands-off
- `config.yaml → upload.privacy` starts as `private` so you can review quality first.
  When you change it to `public`, each Short is scheduled to go live at the next slot in `publish_times` (US Eastern).
- `run_daily.ps1` is the daily job. It is registered with Windows Task Scheduler and runs whenever the laptop is on.
