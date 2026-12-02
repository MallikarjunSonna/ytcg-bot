"""Spell digits as spoken Hindi for the narrator (captions keep the digits).

1941 -> उन्नीस सौ इकतालीस (years 1100-1999 are read in hundreds), 2018 -> दो हज़ार अठारह,
125000 -> एक लाख पच्चीस हज़ार, 1,25,000 / 125,000 -> same, 3.5 -> साढ़े तीन (only .5), 12वीं -> बारहवीं.
"""
import re

_UNITS = ("शून्य एक दो तीन चार पाँच छह सात आठ नौ दस ग्यारह बारह तेरह चौदह पंद्रह सोलह सत्रह अठारह उन्नीस बीस "
          "इक्कीस बाईस तेईस चौबीस पच्चीस छब्बीस सत्ताईस अट्ठाईस उनतीस तीस इकतीस बत्तीस तैंतीस चौंतीस पैंतीस "
          "छत्तीस सैंतीस अड़तीस उनतालीस चालीस इकतालीस बयालीस तैंतालीस चवालीस पैंतालीस छियालीस सैंतालीस अड़तालीस "
          "उनचास पचास इक्यावन बावन तिरपन चौवन पचपन छप्पन सत्तावन अट्ठावन उनसठ साठ इकसठ बासठ तिरसठ चौंसठ पैंसठ "
          "छियासठ सड़सठ अड़सठ उनहत्तर सत्तर इकहत्तर बहत्तर तिहत्तर चौहत्तर पचहत्तर छिहत्तर सतहत्तर अठहत्तर "
          "उन्यासी अस्सी इक्यासी बयासी तिरासी चौरासी पचासी छियासी सत्तासी अट्ठासी नवासी नब्बे इक्यानवे बानवे "
          "तिरानवे चौरानवे पचानवे छियानवे सत्तानवे अट्ठानवे निन्यानवे").split()
assert len(_UNITS) == 100


def number_words(n: int, year: bool = False) -> str:
    if n < 100:
        return _UNITS[n]
    if year and 1100 <= n <= 1999:  # सन 1857 -> अठारह सौ सत्तावन
        hi, lo = divmod(n, 100)
        return f"{_UNITS[hi]} सौ" + (f" {_UNITS[lo]}" if lo else "")
    parts = []
    for size, name in ((10 ** 7, "करोड़"), (10 ** 5, "लाख"), (1000, "हज़ार"), (100, "सौ")):
        q, n = divmod(n, size)
        if q:
            parts.append(f"{number_words(q)} {name}")
    if n:
        parts.append(_UNITS[n])
    return " ".join(parts)


_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
_ORD = {1: "पहली", 2: "दूसरी", 3: "तीसरी", 4: "चौथी", 6: "छठी"}


def spell_numbers(text: str) -> str:
    def sub(m: re.Match) -> str:
        raw = m.group(0)
        after = text[m.end():m.end() + 3]
        whole, _, frac = raw.replace(",", "").partition(".")
        if not whole.isdigit():
            return raw
        n = int(whole)
        if frac:
            if frac.rstrip("0") == "5" and n:
                return "साढ़े " + number_words(n)
            return number_words(n) + " दशमलव " + " ".join(_UNITS[int(d)] for d in frac)
        if after.startswith(("वीं", "वां", "वाँ", "वें")):  # 12वीं -> बारहवीं (suffix stays in the text)
            return _ORD.get(n, number_words(n)).removesuffix("ी") if n in _ORD else number_words(n)
        year = len(whole) == 4 and "," not in raw
        return number_words(n, year=year)
    return _NUM.sub(sub, text)
