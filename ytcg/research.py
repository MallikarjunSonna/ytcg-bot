"""Free fact sources for the Researcher agent: Wikipedia (no key needed)."""
import time

import requests

WIKI_API = "https://en.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "YTCG-research/1.0 (educational Shorts; contact via project owner)"}


def _get(params: dict) -> dict:
    """GET with polite retries: Wikipedia answers 429/5xx when busy; back off instead of failing the run."""
    for attempt in range(5):
        r = requests.get(WIKI_API, headers=HEADERS, timeout=30, params=params)
        if r.status_code not in (429, 500, 502, 503, 504):
            r.raise_for_status()
            data = r.json()
            if "query" in data:
                return data
            if attempt == 4:  # busy servers also answer 200 with {"error": ...}
                raise RuntimeError(f"Wikipedia: {str(data.get('error'))[:200]}")
        time.sleep(float(r.headers.get("Retry-After") or 0) or 5 * 2 ** attempt)
    r.raise_for_status()
    return r.json()


def wikipedia(query: str, max_chars: int = 3500) -> dict | None:
    """Return {title, url, text} for the best Wikipedia article matching `query`."""
    hits = _get({"action": "query", "list": "search", "srsearch": query, "srlimit": 1,
                 "format": "json"})["query"]["search"]
    if not hits:
        return None
    title = hits[0]["title"]
    data = _get({"action": "query", "prop": "extracts", "explaintext": 1, "redirects": 1,
                 "titles": title, "format": "json"})
    page = next(iter(data["query"]["pages"].values()))
    text = page.get("extract", "")
    # Skip reference-style tail sections; keep the informative top of the article.
    for marker in ("\n== See also", "\n== References", "\n== Notes"):
        text = text.split(marker)[0]
    return {
        "title": title,
        "url": "https://en.wikipedia.org/wiki/" + title.replace(" ", "_"),
        "text": text[:max_chars],
    }
