"""Country and macro series from the dissertation database, read over its local API (``country_data serve``).

That project stays separate: nothing is copied and nothing is imported. When its API is not running, the answer says so.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from datetime import date
from typing import Any

from ideation.agents.facts import Dossier, Section, Table

LOCAL = re.compile(r"https?://(?:127\.0\.0\.1|localhost)(?::\d+)?(?:/|$)")
STOP = set(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "did",
        "do",
        "does",
        "for",
        "from",
        "has",
        "have",
        "how",
        "in",
        "is",
        "it",
        "its",
        "last",
        "latest",
        "me",
        "much",
        "now",
        "of",
        "on",
        "or",
        "over",
        "show",
        "tell",
        "than",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "what",
        "when",
        "which",
        "who",
        "why",
        "will",
        "with",
        "year",
        "years",
        "country",
        "economy",
        "economic",
        "compare",
        "compared",
        "versus",
        "vs",
        "between",
        "data",
        "rate",
    ]
)
ALIASES: dict[str, tuple[str, ...]] = {
    "USA": ("us", "usa", "u.s.", "america", "united states", "american"),
    "GBR": ("uk", "britain", "british"),
    "CHN": ("china", "chinese"),
    "IND": ("indian",),
    "JPN": ("japanese",),
    "DEU": ("german",),
    "KOR": ("korea", "south korea", "korean"),
    "RUS": ("russia", "russian"),
    "VNM": ("vietnam",),
    "TUR": ("turkey", "turkish"),
    "ARE": ("uae",),
}
CONCEPTS: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = tuple((re.compile(p, re.I), w) for p, w in (
    (r"\binflation|consumer prices|\bcpi\b", ("consumer price", "inflation", "cpi")),
    (r"\bgdp\b|economic growth|\bgrowth of the economy", ("real gdp growth", "gdp growth", "gdp")),
    (r"interest rate|policy rate|repo|central bank", ("policy rate", "central bank policy")),
    (r"bond yield|10[- ]year|government bond", ("10-year", "government bond", "yield")),
    (r"unemployment|jobless", ("unemployment",)),
    (r"debt", ("government debt", "debt service", "credit-to-gdp", "debt")),
    (r"exchange rate|currency|rupee|\bfx\b", ("exchange rate", "per usd", "real effective")),
    (r"\bexports?\b|\bimports?\b|trade balance|current account", ("exports", "imports", "current account", "trade")),
    (r"population|demograph", ("population",)),
    (r"stock market|equity index|index level", ("equity index", "stock index", "index")),
    (r"politic|governance|corruption|rule of law", ("governance", "rule of law", "corruption", "political")),
    (r"credit|lending", ("credit",)),
))  # fmt: skip


class WorldUnavailable(RuntimeError):  # noqa: N818
    """The country database's API did not answer."""


class World:
    def __init__(self, url: str, timeout: float = 20.0) -> None:
        if not LOCAL.match(url):
            raise ValueError("the country database is read on this computer only")
        self.url, self.timeout = url.rstrip("/"), timeout
        self._meta: dict[str, Any] | None = None

    def get(self, path: str, **params: Any) -> Any:
        q = f"?{urllib.parse.urlencode(params)}" if params else ""
        try:
            with urllib.request.urlopen(f"{self.url}{path}{q}", timeout=self.timeout) as r:  # noqa: S310 -- LOCAL only
                return json.loads(r.read())
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise WorldUnavailable("the country database is not running (start the dissertation viewer's API)") from exc

    @property
    def meta(self) -> dict[str, Any]:
        if self._meta is None:
            m = self.get("/meta")
            if m.get("series"):
                self._meta = m
            return m
        return self._meta

    def up(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.url}/health", timeout=2):  # noqa: S310
                return True
        except (urllib.error.URLError, OSError):
            return False

    @property
    def names(self) -> dict[str, str]:
        """India is the home market, so the ranking of foreign markets leaves it out."""
        return {"IND": "India"} | {c["iso3"]: c["name"] for c in self.meta.get("countries", [])}

    # ── finding ─────────────────────────────────────────────────────────────────────────────────────────────────
    def countries(self, text: str) -> list[str]:
        """Countries named in the text, in order of appearance."""
        low, hits = f" {re.sub(r'[^a-z0-9. ]', ' ', text.lower())} ", {}
        names = {i: (n.lower(), *ALIASES.get(i, ())) for i, n in self.names.items()}
        for iso, options in names.items():
            at = [i for o in options if (i := low.find(f" {o} ")) >= 0]
            if at and not (iso == "USA" and at == [low.find(" us ")] and not re.search(r"\bUS\b", text)):
                hits[iso] = min(at)
        return sorted(hits, key=hits.get)

    def search(self, text: str, iso3: str, n: int = 6) -> list[dict[str, Any]]:
        """The country's series whose names fit the question best; fresher and longer series win ties."""
        phrases = [w for rx, ws in CONCEPTS if rx.search(text) for w in ws]
        words = [w for w in re.findall(r"[a-z]{3,}", text.lower()) if w not in STOP]
        scored = []
        for s in self.meta.get("series", []):
            if s["country_iso3"] != iso3 or not s.get("n_obs"):
                continue
            name = f"{s['name']} {s.get('subcategory') or ''}".lower()
            score = sum(3.0 / (1 + i % 4) for i, p in enumerate(phrases) if p in name) + sum(
                0.5 for w in words if w in name
            )
            if score > 0:
                scored.append((score, s.get("last_date") or "", s["n_obs"], s))
        scored.sort(key=lambda x: x[:3], reverse=True)
        return [x[3] for x in scored[:n]]

    # ── reading ─────────────────────────────────────────────────────────────────────────────────────────────────
    def section(self, text: str, isos: list[str]) -> Section:
        """Latest values, and the values a year before, as facts with their dates."""
        names = self.names
        s = Section("world", "Country data")
        rows = []
        for iso in isos[:4]:
            found = self.search(text, iso)
            if not found:
                s.gaps.append(_gap(iso, names.get(iso, iso)))
                continue
            last = {x["code"]: x for x in self.get(f"/profile/{iso}")["series"]}
            for m in found:
                v = last.get(m["code"])
                if v is None or v.get("last") is None:
                    continue
                key, day = key_of(m["code"]), date.fromisoformat(v["last_date"][:10])
                label = f"{names.get(iso, iso)}: {m['name']}"
                s.add(key, label, number(v["last"], m["unit"]), "text", day, m["source"], m["code"])
                if v.get("year_ago") is not None:
                    s.add(
                        f"{key}_before",
                        f"{label}, a year earlier",
                        number(v["year_ago"], m["unit"]),
                        "text",
                        day,
                        m["source"],
                        m["code"],
                    )
                rows.append(
                    [
                        names.get(iso, iso),
                        m["name"],
                        number(v["last"], m["unit"]),
                        number(v.get("year_ago"), m["unit"]),
                        day,
                        m["code"],
                    ]
                )
        s.tables.append(
            Table(
                "latest",
                "Latest values",
                ["Country", "Series", "Latest", "A year earlier", "Date", "Code"],
                rows,
                ["text", "text", "text", "text", "date", "text"],
                None,
                "dissertation country database",
            )
        )
        return s

    def dossier(self, text: str, isos: list[str], today: date) -> Dossier:
        d = Dossier(0, "WORLD", "Country data", today)
        d.put(self.section(text, isos))
        return d


def _gap(iso: str, name: str) -> Any:
    from ideation.agents.facts import Gap

    return Gap(f"world.{iso.lower()}", name, "no stored series matches the question")


def key_of(code: str) -> str:
    return "world." + re.sub(r"[^a-z0-9]+", "_", code.lower()).strip("_")


def number(v: float | None, unit: str) -> str | None:
    """A value with its unit, short enough to read."""
    if v is None:
        return None
    u = (unit or "").strip()
    a = abs(v)
    text = (
        f"{v / 1e9:,.1f} billion"
        if a >= 1e10
        else f"{v / 1e6:,.1f} million"
        if a >= 1e7
        else f"{v:,.0f}"
        if a >= 1000
        else f"{v:,.2f}"
    )
    if u.lower() in ("%", "pct", "percent") or u.startswith("pct "):
        return f"{text}% {u[4:]}".strip()
    return f"{text} {u}".strip()
