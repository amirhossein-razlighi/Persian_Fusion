"""Find which Ganjoor poems a manuscript page holds, from rough OCR readings of its lines.

External manuscript pages (Chester Beatty, Commons, museums) are not linked to a poem the way Ganjoor's own pages
are. Each line reading is matched against an index of character trigrams over every misra in the corpus; poems are
scored by how many readings hit one of their misras well, and the top poems' couplets are returned in the same shape
as a Ganjoor page record's ``poems`` field, so ``localize_text.py`` can run its normal CER matching against them.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict

from persian_fusion.text import normalize


def grams(s: str, n: int = 3) -> set[str]:
    s = "".join(normalize(s, keep_diacritics=False).split())
    return {s[i:i + n] for i in range(len(s) - n + 1)}


class PoemIndex:
    def __init__(self, rows: list[dict]):
        """rows: Ganjoor couplet records (``text`` = "misra1\\nmisra2", ``poem_url``, ``poet``)."""
        self.poems: dict[str, list[list[str]]] = defaultdict(list)
        self.poet: dict[str, str] = {}
        self.misra: list[tuple[str, int]] = []      # (poem_url, n_grams)
        self.inv: dict[str, list[int]] = defaultdict(list)
        for r in rows:
            url = r.get("poem_url")
            halves = [h for h in r["text"].split("\n") if h.strip()]
            if not url or not halves:
                continue
            self.poems[url].append(halves)
            self.poet[url] = r.get("poet", "")
            for h in halves:
                g = grams(h)
                if len(g) < 4:
                    continue
                k = len(self.misra)
                self.misra.append((url, len(g)))
                for x in g:
                    self.inv[x].append(k)

    @classmethod
    def from_jsonl(cls, path: str, poets: set[str] | None = None) -> "PoemIndex":
        rows = [json.loads(l) for l in open(path, encoding="utf-8")]
        if poets:
            rows = [r for r in rows if r.get("poet") in poets]
        return cls(rows)

    def best_misras(self, reading: str, k: int = 5) -> list[tuple[float, str]]:
        """Top-k (dice score, poem_url) misras for one reading."""
        g = grams(reading)
        if len(g) < 4:
            return []
        hits = Counter()
        for x in g:
            for j in self.inv.get(x, ()):
                hits[j] += 1
        out = []
        for j, h in hits.most_common(k * 4):
            url, n = self.misra[j]
            out.append((2 * h / (n + len(g)), url))
        return sorted(out, reverse=True)[:k]

    def poems_for(self, readings: list[str], top: int = 3, min_dice: float = 0.45) -> list[dict]:
        """Poems voted for by the page's readings (each reading votes once, for the poem of its best misra)."""
        votes = Counter()
        for r in readings:
            b = self.best_misras(r, k=1)
            if b and b[0][0] >= min_dice:
                votes[b[0][1]] += 1
        return [{"url": u, "poet": self.poet[u], "votes": v, "couplets": self.poems[u]}
                for u, v in votes.most_common(top)]
