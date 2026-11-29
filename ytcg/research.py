"""Free fact sources for the Researcher agent: Wikipedia (no key needed)."""
import requests

WIKI_API = "https://en.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "YTCG-research/1.0 (educational Shorts; contact via project owner)"}


def wikipedia(query: str, max_chars: int = 3500) -> dict | None:
    """Return {title, url, text} for the best Wikipedia article matching `query`."""
    r = requests.get(WIKI_API, headers=HEADERS, timeout=30, params={
        "action": "query", "list": "search", "srsearch": query,
        "srlimit": 1, "format": "json",
    })
    r.raise_for_status()
    hits = r.json()["query"]["search"]
    if not hits:
        return None
    title = hits[0]["title"]
    r = requests.get(WIKI_API, headers=HEADERS, timeout=30, params={
        "action": "query", "prop": "extracts", "explaintext": 1, "redirects": 1,
        "titles": title, "format": "json",
    })
    r.raise_for_status()
    page = next(iter(r.json()["query"]["pages"].values()))
    text = page.get("extract", "")
    # Skip reference-style tail sections; keep the informative top of the article.
    for marker in ("\n== See also", "\n== References", "\n== Notes"):
        text = text.split(marker)[0]
    return {
        "title": title,
        "url": "https://en.wikipedia.org/wiki/" + title.replace(" ", "_"),
        "text": text[:max_chars],
    }
