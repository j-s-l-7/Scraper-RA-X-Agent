# ruff: noqa: E501
"""Find the companies a question is about: tickers, names, former names and tickers, and common short forms.

Many Indian tickers and names are ordinary words (FOCUS, TOTAL, RACE, IDEA, ALL). A word in lower case counts only when
it is not in ``COMMON``; a word in capitals counts as a ticker. The longest phrase wins, then the larger company.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

import pandas as pd

ALIASES = {
    "sbi": "SBIN", "state bank": "SBIN", "l&t": "LT", "larsen": "LT", "m&m": "M&M", "mahindra": "M&M",
    "hul": "HINDUNILVR", "hindustan unilever": "HINDUNILVR", "airtel": "BHARTIARTL", "infosys": "INFY",
    "kotak": "KOTAKBANK", "bajaj finance": "BAJFINANCE", "dmart": "DMART", "nykaa": "NYKAA", "paytm": "PAYTM",
    "ril": "RELIANCE", "tata steel": "TATASTEEL", "sun pharma": "SUNPHARMA", "asian paints": "ASIANPAINT",
    "ultratech": "ULTRACEMCO", "maruti": "MARUTI", "hdfc bank": "HDFCBANK", "icici bank": "ICICIBANK",
    "axis bank": "AXISBANK", "zomato": "ETERNAL", "hcl tech": "HCLTECH", "tech mahindra": "TECHM",
    "indigo": "INDIGO", "vodafone idea": "IDEA", "adani ports": "ADANIPORTS", "coal india": "COALINDIA",
}  # fmt: skip
_COMMON = """
    a about above accuracy ace action advance advanced affordable all also amber an and any apex are art as ask
    asset at average axis bad bang bank bear best beta better between big bright bull but buy buying by call
    campus can capital card cards care career cash cheap choice city clean close coal coffee comfort commercial companies
    company compare compared comparison competent computer consumer container control could credit crest crown
    data day de dear debt deep den diamond dish dividend do does dollar down dynamic earnings east eastern easy
    education electronics elevate empire empower energy entertainment equity etf ever excel exit fact fair
    federal finance financial fine flair focus for force forecast from frontier fund fusion galaxy garden
    gateway general german give glass global globe gold golden good grand great growth had hal has have he
    health heritage high hold home horizon how i idea in india indian industry infra insurance intense into
    invest investing investment investor is it its just knack knowledge landmark large last leap less liberty
    life list long loss low magnum margin marine market markets mask master me media medium metal metropolis mid
    midwest modern money month more motor much music my natural near next nile no north northern not now nucleus
    of oil on one onward or orbit other our outlook over own pace page panorama par park peer peers permanent
    persistent platinum plaza popular portfolio power premier prestige price priority profit prudent pyramid
    quality quarter quick race rail rain rainbow rate ratio real reliable responsive restaurant results retail
    return returns revenue right risk risks robust route royal safari sail sales satin sector sectors sell
    selling share shares short should show sigma signature silver sky small software solar some southern
    spectrum sport star stock stocks strong sunshine supreme swing take target tax tell term than that the their
    them then there these they thing think this ti til time tips to top total trade trident up urban us
    valuation value versus very view vital vs was we wealth week well what when where whether which while who
    why will with worth would year years yes you your
"""
COMMON = frozenset(_COMMON.split())
LEGAL = re.compile(r"\b(ltd|limited|pvt|private|inc)\b")
SUFFIX = re.compile(r"\b(ltd|limited|the|india|indian|co|company|corporation|corp|pvt|private|inc)\b")
WORD = re.compile(r"[A-Za-z0-9&][A-Za-z0-9&\-.']*")
MAX_WORDS = 7


def normal(text: str, drop: re.Pattern[str] = SUFFIX) -> str:
    """Lower case without punctuation and legal suffixes; ``drop=LEGAL`` keeps words such as India."""
    t = re.sub(r"\(.*?\)", " ", text.lower())
    t = re.sub(r"[^a-z0-9& ]", " ", t)
    return " ".join(drop.sub(" ", t).split())


@dataclass(frozen=True)
class Match:
    company_id: int
    symbol: str
    name: str
    phrase: str
    how: str
    others: tuple[str, ...] = ()
    """Other tickers the same words could have meant."""


class Names:
    def __init__(
        self, table: pd.DataFrame, symbol_changes: pd.DataFrame | None = None, name_changes: pd.DataFrame | None = None
    ) -> None:
        """``table``: index company_id with symbol, name, mcap."""
        size = table["mcap"].fillna(0).to_dict()
        self.name = table["name"].to_dict()
        self.symbol = {int(c): str(s) for c, s in table["symbol"].items()}
        self.by_symbol = {s.upper(): c for c, s in self.symbol.items()}
        self.former: dict[str, int] = {}
        phrases: dict[str, set[int]] = defaultdict(set)
        self.exact: dict[str, int] = {}
        self.full: dict[str, int] = {}
        for cid, nm in self.name.items():
            words = normal(str(nm)).split()
            self.exact.setdefault(" ".join(words), int(cid))
            self.full[normal(str(nm), LEGAL)] = int(cid)
            for n in range(1, len(words) + 1):
                phrases[" ".join(words[:n])].add(int(cid))
        if symbol_changes is not None:
            for r in symbol_changes.itertuples():  # follow chains to the ticker of today
                new = self.by_symbol.get(str(r.new_symbol).upper()) or self.former.get(str(r.new_symbol).upper())
                if new and str(r.old_symbol).upper() not in self.by_symbol:
                    self.former[str(r.old_symbol).upper()] = new
        if name_changes is not None:
            for r in name_changes.itertuples():
                cid = self.by_symbol.get(str(r.symbol).upper()) or self.former.get(str(r.symbol).upper())
                key = normal(str(r.old_name))
                if cid and key and key not in phrases:
                    phrases[key].add(cid)
        for alias, sym in ALIASES.items():
            if sym in self.by_symbol:
                phrases[alias] = {self.by_symbol[sym]}
        self.phrases = {k: sorted(v, key=lambda c: -size.get(c, 0)) for k, v in phrases.items()}

    def _match(self, cid: int, phrase: str, how: str, others: Iterable[int] = ()) -> Match:
        return Match(cid, self.symbol[cid], str(self.name[cid]), phrase, how,
                     tuple(self.symbol[o] for o in list(others)[:4] if o != cid))  # fmt: skip

    def _phrase(self, words: list[str], whole: bool) -> Match | None:
        raw = " ".join(words)
        if len(words) == 1:
            w = words[0].rstrip(".'")
            up = w.upper()
            typed_as_ticker = w == up and len(w) >= 2 and (not w.isdigit())
            if typed_as_ticker or whole or (w.lower() not in COMMON and len(w) >= 3):
                if up in self.by_symbol:
                    return self._match(self.by_symbol[up], raw, "symbol")
                if up in self.former:
                    return self._match(self.former[up], raw, "former ticker")
        full = normal(raw, LEGAL)
        if len(words) > 1 and full in self.full:
            return self._match(self.full[full], raw, "name", self.phrases.get(normal(raw), ()))
        key = normal(raw)
        if not key or (len(key.split()) == 1 and key in COMMON and not whole):
            return None
        if key in self.exact:
            return self._match(self.exact[key], raw, "name", self.phrases.get(key, ()))
        ids = self.phrases.get(key)
        if not ids or (len(key.split()) == 1 and len(key) < 4 and key not in ALIASES and not whole):
            return None
        return self._match(ids[0], raw, "name" if len(ids) == 1 else "start of name", ids[1:])

    def one(self, text: str) -> Match | None:
        """The whole text is one company reference (a command-line argument)."""
        return self._phrase(text.split(), True) if text.strip() else None

    def find(self, text: str) -> list[Match]:
        """Every company named in a sentence, in order, longest phrase first at each position."""
        words = WORD.findall(text)
        out: list[Match] = []
        i = 0
        while i < len(words):
            for n in range(min(MAX_WORDS, len(words) - i), 0, -1):
                chunk = words[i : i + n]
                if n > 1 and {chunk[0].lower(), chunk[-1].lower()} & {"and", "vs", "of", "or", "the"}:
                    continue  # a phrase starts and ends with a real word of the name
                m = self._phrase(chunk, False)
                if m is None and re.search(r"['’]s$", chunk[-1]):  # "Reliance's debt"
                    m = self._phrase([*chunk[:-1], chunk[-1][:-2]], False)
                if m:
                    if m.company_id not in {x.company_id for x in out}:
                        out.append(m)
                    i += n
                    break
            else:
                i += 1
        return out

    def unknown(self, text: str) -> list[str]:
        """Words typed like a ticker, and capitalised names after the first word, that match no company."""
        found = {w for m in self.find(text) for w in m.phrase.split()}
        names = [n for n in re.findall(r"(?<=\s)[A-Z][a-z]{3,}(?: [A-Z][a-z]+)*", text)
                 if not {w.lower() for w in n.split()} <= COMMON and not found & set(n.split())]  # fmt: skip
        return names + [w for w in WORD.findall(text) if re.fullmatch(r"[A-Z][A-Z0-9&\-]{2,}", w) and w not in found
                and w.lower() not in COMMON and w not in NOT_TICKERS]  # fmt: skip


_NOT_TICKERS = """
    AND BSE CAGR CAPEX CEO CFO DCF DII EBIT EBITDA EPS ETF EV FCF FII FOR FPI FY IPO MACD NAV NBFC NIFTY NPA NSE
    OPM PAT PBT PEG PSU QIP QOQ ROA ROCE ROE ROIC RSI SEBI SENSEX SIP SMA THE TTM USD USDINR VIX YOY
"""
NOT_TICKERS = frozenset(_NOT_TICKERS.split())
