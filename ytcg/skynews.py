"""Real sky, real data: every Cosmos Short starts from a real event in a public science feed.

No other channel can copy the video, because it is about something that is actually happening this week:
- asteroid: NASA/JPL close approaches (next 10 days, closest first)        ssd-api.jpl.nasa.gov/cad.api
- fireball: NASA/JPL fireballs (meteors that exploded in the atmosphere)    ssd-api.jpl.nasa.gov/fireball.api
- solar: NOAA GOES X-ray flares (M and X class) and geomagnetic storms      services.swpc.noaa.gov
- exoplanet: an extreme real world from the NASA Exoplanet Archive          exoplanetarchive.ipac.caltech.edu
- launch: the next notable rocket launch                                    ll.thespacedevs.com (free tier)
- sky: meteor shower peaks coming up in the next 12 days
All free, no key. Each event has a stable id, so it is never used twice.
Every seed returns {id, name, category, hook, facts: [str], source: {title, url, text}, wiki: [background]}.
"""
import json
import math
import random
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

UA = {"User-Agent": "ytcg-skynews/1.0"}
LD_KM = 384_400  # mean Earth-Moon distance
AU_KM = 149_597_871


def _get(url: str, timeout: int = 25):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _miles(km: float) -> str:
    return f"{km * 0.621371:,.0f} miles ({km:,.0f} km)"


def _size_from_h(h: float) -> tuple[float, float]:
    """Diameter range in meters from absolute magnitude H (albedo 0.25 .. 0.05: the standard estimate)."""
    d = lambda p: 1329 / math.sqrt(p) * 10 ** (-h / 5) * 1000
    return d(0.25), d(0.05)


def asteroids(days: int = 10) -> list[dict]:
    q = urllib.parse.urlencode({"date-min": "now", "date-max": f"+{days}", "dist-max": "0.05",
                                "diameter": "true", "fullname": "true", "sort": "dist"})
    data = _get(f"https://ssd-api.jpl.nasa.gov/cad.api?{q}")
    f = data["fields"]
    out = []
    soon = datetime.now(timezone.utc) + timedelta(hours=14)  # still ahead when the Short goes public
    rows = []
    for row in data.get("data", []):
        r = dict(zip(f, row))
        when = datetime.strptime(r["cd"], "%Y-%b-%d %H:%M").replace(tzinfo=timezone.utc)
        lo, hi = _size_from_h(float(r["h"]))
        size = float(r["diameter"]) * 1000 if r.get("diameter") else (lo + hi) / 2
        if when < soon or size < 8:
            continue  # gone before anyone watches, or a pebble nobody cares about
        rows.append((size / (float(r["dist"]) * AU_KM / LD_KM), r))  # drama = size against closeness
    for _, r in sorted(rows, key=lambda x: -x[0])[:8]:
        dist_km = float(r["dist"]) * AU_KM
        lo, hi = _size_from_h(float(r["h"]))
        speed = float(r["v_rel"])
        when = datetime.strptime(r["cd"], "%Y-%b-%d %H:%M").replace(tzinfo=timezone.utc)
        name = r["fullname"].strip().strip("()").strip()
        size = (f"{float(r['diameter']) * 1000:,.0f} meters" if r.get("diameter")
                else f"about {lo:,.0f} to {hi:,.0f} meters wide (estimated from its brightness)")
        facts = [
            f"Asteroid {name} makes its closest approach to Earth on {when:%B %d, %Y} at {when:%H:%M} UTC.",
            f"At closest approach it passes {_miles(dist_km)} from Earth, which is {dist_km / LD_KM:.2f} times "
            f"the distance to the Moon.",
            f"Its size is {size}.",
            f"It moves at {speed:.1f} km per second relative to Earth, about {speed * 2236.94:,.0f} mph.",
            "Source: NASA/JPL Center for Near-Earth Object Studies close-approach data.",
        ]
        if dist_km < LD_KM:
            facts.append("It passes closer to Earth than the Moon does.")
        out.append({"id": f"cad-{name.strip('() ').replace(' ', '')}-{when:%Y%m%d}", "name": f"Asteroid {name}",
                    "category": "asteroid", "when": when.isoformat(),
                    "hook": f"{name} passes {dist_km / LD_KM:.2f} lunar distances from Earth on {when:%b %d}, "
                            f"{size.split(' (')[0]}",
                    "facts": facts, "wiki": ["Near-Earth object", "Asteroid impact avoidance"],
                    "source": {"title": f"NASA/JPL close approach: {name}",
                               "url": f"https://ssd.jpl.nasa.gov/tools/sbdb_lookup.html#/?sstr="
                                      f"{urllib.parse.quote(name.strip('() '))}"}})
    return out


def fireballs(limit: int = 8) -> list[dict]:
    data = _get(f"https://ssd-api.jpl.nasa.gov/fireball.api?limit={limit}")
    f = data["fields"]
    out = []
    for row in data.get("data", []):
        r = dict(zip(f, row))
        when = datetime.strptime(r["date"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        kt = float(r["impact-e"])
        facts = [f"On {when:%B %d, %Y} at {when:%H:%M} UTC a fireball (a small asteroid) exploded in Earth's "
                 f"atmosphere, detected by US government sensors and published by NASA/JPL.",
                 f"Its impact energy was {kt} kilotons of TNT; the Hiroshima bomb was about 15 kilotons.",
                 f"It radiated {r['energy']} x 10^10 joules of light."]
        if r.get("lat"):
            facts.append(f"It exploded over {r['lat']}°{r['lat-dir']} {r['lon']}°{r['lon-dir']}"
                         + (f", {r['alt']} km (about {float(r['alt']) * 0.621:.0f} miles) up" if r.get("alt") else "")
                         + ".")
        if r.get("vel"):
            facts.append(f"It hit the air at {r['vel']} km per second, about {float(r['vel']) * 2236.94:,.0f} mph.")
        out.append({"id": f"fireball-{when:%Y%m%d%H%M}", "name": f"Fireball of {when:%B %d}", "category": "fireball",
                    "when": when.isoformat(), "hook": f"{kt} kt explosion in the sky on {when:%b %d}",
                    "facts": facts, "wiki": ["Bolide", "Chelyabinsk meteor"],
                    "source": {"title": "NASA/JPL CNEOS fireball data", "url": "https://cneos.jpl.nasa.gov/fireballs/"}})
    return [x for x in out if datetime.fromisoformat(x["when"]) > datetime.now(timezone.utc) - timedelta(days=120)]


def solar() -> list[dict]:
    out = []
    flares = _get("https://services.swpc.noaa.gov/json/goes/primary/xray-flares-7-day.json")
    for fl in flares:
        cls = str(fl.get("max_class") or "")
        if not cls or cls[0] not in "MX":
            continue
        when = datetime.fromisoformat(fl["max_time"].replace("Z", "+00:00"))
        facts = [f"On {when:%B %d, %Y} at {when:%H:%M} UTC the Sun fired a class {cls} solar flare, measured by "
                 f"the NOAA GOES satellite.",
                 "Flares are ranked A, B, C, M and X; each letter is ten times stronger than the one before, "
                 "and X is the strongest class.",
                 "Source: NOAA Space Weather Prediction Center."]
        out.append({"id": f"flare-{when:%Y%m%d%H%M}", "name": f"{cls} solar flare", "category": "solar",
                    "when": when.isoformat(), "hook": f"{cls}-class flare on {when:%b %d}", "facts": facts,
                    "wiki": ["Solar flare", "Coronal mass ejection"],
                    "source": {"title": "NOAA SWPC GOES X-ray flares",
                               "url": "https://www.swpc.noaa.gov/products/goes-x-ray-flux"}})
    kp = _get("https://services.swpc.noaa.gov/products/noaa-planetary-k-index.json")
    rows = [r for r in kp if isinstance(r, dict) and float(r.get("Kp", 0)) >= 5]
    if rows:
        top = max(rows, key=lambda r: float(r["Kp"]))
        when = datetime.fromisoformat(top["time_tag"]).replace(tzinfo=timezone.utc)
        g = min(5, int(float(top["Kp"])) - 4)
        out.append({"id": f"storm-{when:%Y%m%d}", "name": f"G{g} geomagnetic storm", "category": "solar",
                    "when": when.isoformat(), "hook": f"Kp {top['Kp']} storm on {when:%b %d}: auroras further south",
                    "facts": [f"On {when:%B %d, %Y} Earth's magnetic field reached Kp {top['Kp']}, a G{g} "
                              f"geomagnetic storm on NOAA's 1-to-5 scale.",
                              "Storms like this push the northern lights much further from the poles than usual.",
                              "Source: NOAA Space Weather Prediction Center planetary K-index."],
                    "wiki": ["Geomagnetic storm", "Aurora"],
                    "source": {"title": "NOAA SWPC planetary K-index",
                               "url": "https://www.swpc.noaa.gov/products/planetary-k-index"}})
    return out


EXO_SQL = ("select pl_name,hostname,disc_year,disc_facility,pl_rade,pl_bmasse,pl_eqt,pl_orbper,sy_dist "
           "from pscomppars where pl_rade is not null and pl_eqt is not null and sy_dist is not null "
           "and pl_orbper is not null")


def exoplanets(k: int = 10) -> list[dict]:
    """Extreme real worlds: hottest, shortest year, Earth-sized and temperate, closest. A different one each time."""
    q = urllib.parse.quote(EXO_SQL)
    rows = _get(f"https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query={q}&format=json", timeout=60)
    picks = []
    picks += sorted(rows, key=lambda r: -r["pl_eqt"])[:40]                                   # hottest
    picks += sorted(rows, key=lambda r: r["pl_orbper"])[:40]                                 # shortest year
    picks += [r for r in rows if 0.8 <= r["pl_rade"] <= 1.4 and 200 <= r["pl_eqt"] <= 320]  # Earth-like
    picks += sorted(rows, key=lambda r: r["sy_dist"])[:30]                                   # nearest
    random.shuffle(picks)
    out, seen = [], set()
    for r in picks:
        if r["pl_name"] in seen:
            continue
        seen.add(r["pl_name"])
        ly = r["sy_dist"] * 3.26156
        temp_f = (r["pl_eqt"] - 273.15) * 9 / 5 + 32
        days = r["pl_orbper"]
        year = f"{days * 24:.1f} hours" if days < 1 else f"{days:,.1f} Earth days"
        facts = [f"{r['pl_name']} is a real planet orbiting the star {r['hostname']}, {ly:,.0f} light-years from "
                 f"Earth, discovered in {r['disc_year']} by {r['disc_facility']}.",
                 f"It is {r['pl_rade']:.2f} times as wide as Earth.",
                 f"Its estimated temperature is {r['pl_eqt']:,.0f} kelvin, about {temp_f:,.0f} degrees Fahrenheit.",
                 f"One year there (one orbit of its star) lasts {year}."]
        if r.get("pl_bmasse"):
            facts.append(f"It has about {r['pl_bmasse']:,.1f} times the mass of Earth.")
        facts.append("Source: NASA Exoplanet Archive (Caltech/IPAC).")
        out.append({"id": f"exo-{r['pl_name'].replace(' ', '')}", "name": r["pl_name"], "category": "exoplanet",
                    "hook": f"{r['pl_rade']:.1f}x Earth, {temp_f:,.0f}°F, year = {year}, {ly:,.0f} ly away",
                    "facts": facts, "wiki": ["Exoplanet", "Methods of detecting exoplanets"],
                    "source": {"title": f"NASA Exoplanet Archive: {r['pl_name']}",
                               "url": "https://exoplanetarchive.ipac.caltech.edu/overview/"
                                      + urllib.parse.quote(r["pl_name"])}})
        if len(out) >= k:
            break
    return out


def launches(days: int = 8) -> list[dict]:
    data = _get("https://ll.thespacedevs.com/2.2.0/launch/upcoming/?limit=15")
    out = []
    for r in data.get("results", []):
        m = r.get("mission") or {}
        desc = (m.get("description") or "").strip()
        when = datetime.fromisoformat(r["net"].replace("Z", "+00:00"))
        if len(desc) < 80 or when > datetime.now(timezone.utc) + timedelta(days=days):
            continue  # "Details TBD" launches make no story
        facts = [f"{r['name']} is scheduled to launch on {when:%B %d, %Y} at {when:%H:%M} UTC from "
                 f"{r['pad']['location']['name']}.",
                 f"Mission: {desc}",
                 f"Rocket: {r['rocket']['configuration']['full_name'] if r.get('rocket') else ''}; launch provider: "
                 f"{(r.get('launch_service_provider') or {}).get('name', '')}.",
                 "Launch times can change; source: The Space Devs Launch Library."]
        out.append({"id": f"launch-{r['id']}", "name": r["name"], "category": "launch", "when": when.isoformat(),
                    "hook": desc[:140], "facts": facts, "wiki": [m.get("name") or r["name"].split("|")[-1].strip()],
                    "source": {"title": f"Launch Library: {r['name']}", "url": r.get("url", "")}})
    return out


# Annual peaks (International Meteor Organization). Rates are the ideal-sky zenithal hourly rate.
SHOWERS = [("Quadrantids", 1, 3, 110), ("Lyrids", 4, 22, 18), ("Eta Aquariids", 5, 6, 50),
           ("Perseids", 8, 12, 100), ("Orionids", 10, 21, 20), ("Leonids", 11, 17, 15),
           ("Geminids", 12, 14, 150), ("Ursids", 12, 22, 10)]


def sky_events(days: int = 12) -> list[dict]:
    now = datetime.now(timezone.utc)
    out = []
    for name, mo, day, zhr in SHOWERS:
        for yr in (now.year, now.year + 1):
            peak = datetime(yr, mo, day, tzinfo=timezone.utc)
            if now - timedelta(days=1) <= peak <= now + timedelta(days=days):
                out.append({"id": f"shower-{name.lower().replace(' ', '')}-{yr}", "name": f"The {name}",
                            "category": "sky", "when": peak.isoformat(),
                            "hook": f"{name} peak around {peak:%B %d}: up to {zhr} meteors an hour in dark skies",
                            "facts": [f"The {name} meteor shower peaks around {peak:%B %d, %Y}.",
                                      f"Under ideal dark skies it can show up to about {zhr} meteors per hour.",
                                      "Source: International Meteor Organization shower calendar."],
                            "wiki": [name, "Meteor shower"],
                            "source": {"title": "IMO meteor shower calendar", "url": "https://www.imo.net/"}})
    return out


FEEDS = {"asteroid": asteroids, "fireball": fireballs, "solar": solar, "exoplanet": exoplanets,
         "launch": launches, "sky": sky_events}


def seeds(log=print) -> list[dict]:
    """Every real story available right now (a feed that is down is skipped)."""
    out = []
    for name, fn in FEEDS.items():
        try:
            got = fn()
            out += got
        except Exception as e:  # one feed down must not stop the channel
            log(f"    [Sky] {name} feed unavailable: {str(e)[:120]}")
    for s in out:
        s["source"]["text"] = "\n".join(s["facts"])
    return out
