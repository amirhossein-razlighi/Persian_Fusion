"""Persian text normalization.

Two levels:

* :func:`normalize` — canonical Persian text for rendering and captions: Arabic
  look-alike letters mapped to their Persian forms, presentation forms folded
  (NFKC), Arabic-Indic digits mapped to Persian digits, tatweel removed, and
  whitespace and ZWNJ (نیم‌فاصله) runs cleaned. Diacritics are kept by default.
* :func:`for_scoring` — an aggressive key for comparing OCR output to a
  reference: also strips diacritics, ZWNJ and all whitespace, because OCR on
  calligraphy rarely recovers spacing and the half-space reliably.
"""

from __future__ import annotations

import re
import unicodedata

ZWNJ = "‌"

# Arabic code points that look like Persian letters but are different characters.
_LETTER_MAP = str.maketrans(
    {
        "ي": "ی",  # ي ARABIC YEH -> ی FARSI YEH
        "ى": "ی",  # ى ALEF MAKSURA -> ی
        "ك": "ک",  # ك ARABIC KAF -> ک KEHEH
        "ۀ": "هٔ",  # ۀ -> ه + hamza above (canonical decomposed form)
        **{chr(0x0660 + i): chr(0x06F0 + i) for i in range(10)},  # ٠-٩ -> ۰-۹
    }
)

# Harakat / tanwin / small marks, superscript alef. Hamza above/below (U+0654/5)
# are excluded on purpose: they distinguish letters (e.g. هٔ) rather than vowels.
_DIACRITICS = re.compile("[ً-ٖٓ-ٰٟۖ-ۭ]")
_TATWEEL = "ـ"
_SPACES = re.compile(r"[ \t  -​ 　]+")
_ZWNJ_RUN = re.compile(f"{ZWNJ}+")
_ZWNJ_AT_SPACE = re.compile(f" ?{ZWNJ} ?")
_BIDI_CONTROLS = re.compile("[‎‏‪-‮⁦-⁩﻿]")


def normalize(text: str, *, keep_diacritics: bool = True) -> str:
    """Canonical Persian text: unified letters, Persian digits, clean spacing."""
    text = unicodedata.normalize("NFKC", text)  # folds Arabic presentation forms
    text = text.translate(_LETTER_MAP)
    text = text.replace(_TATWEEL, "")
    text = _BIDI_CONTROLS.sub("", text)
    if not keep_diacritics:
        text = _DIACRITICS.sub("", text)
    lines = []
    for line in text.splitlines():
        line = _SPACES.sub(" ", line)
        line = _ZWNJ_RUN.sub(ZWNJ, line)
        line = _ZWNJ_AT_SPACE.sub(lambda m: " " if " " in m.group(0) else ZWNJ, line)
        lines.append(line.strip(" " + ZWNJ))
    return "\n".join(lines).strip("\n")


def for_scoring(text: str) -> str:
    """Comparison key: normalized, no diacritics, no ZWNJ, no whitespace."""
    text = normalize(text, keep_diacritics=False)
    text = text.replace("هٔ", "ه")  # ezafe hamza on heh: optional in Persian spelling, readers drop it
    return re.sub(rf"[\s{ZWNJ}]+", "", text)


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance over code points (O(len(a)*len(b)) time, O(len(b)) memory)."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer_any_order(reference: str, hypothesis: str, *, max_lines: int = 7) -> float:
    """CER that ignores the order of the reference lines (misras).

    Calligraphic layouts (beyts set side by side, chalipa diagonals, free
    compositions) have no single reading order, and OCR models often read the
    left misra first. This returns the minimum normalized CER over all
    orderings of the reference lines. Letter- and word-level order *within* a
    line still counts. With more than ``max_lines`` lines it falls back to
    :func:`cer`.
    """
    from itertools import permutations

    lines = [ln for ln in normalize(reference).split("\n") if ln.strip()]
    if len(lines) <= 1 or len(lines) > max_lines:
        return cer(reference, hypothesis)
    hyp = for_scoring(hypothesis)
    best = float("inf")
    for perm in permutations(lines):
        ref = for_scoring("".join(perm))
        best = min(best, edit_distance(ref, hyp) / len(ref))
        if best == 0.0:
            break
    return best


def reverse_words(text: str) -> str:
    """Each line's words in reverse order: undoes a reader that emits RTL words in left-to-right (visual) order."""
    return "\n".join(" ".join(reversed(ln.split())) for ln in text.split("\n"))


def cer_reading(reference: str, hypothesis: str) -> float:
    """:func:`cer_any_order`, also accepting the reading with each line's words reversed.

    Qwen2.5-VL often returns a correct Persian line with its words in left-to-right order («خود همنوعان و» for
    «و همنوعان خود»; stage 0 G0, 2026-12-02), which plain CER scores as 30-70 % error. Known limit: an image that
    really has its words in reversed order is not penalised by this reading.
    """
    return min(cer_any_order(reference, hypothesis), cer_any_order(reference, reverse_words(hypothesis)))


def cer(reference: str, hypothesis: str, *, normalized: bool = True) -> float:
    """Character error rate of ``hypothesis`` against ``reference``.

    With ``normalized=True`` both strings go through :func:`for_scoring` first.
    Can exceed 1.0 when the hypothesis is much longer than the reference.
    """
    if normalized:
        reference, hypothesis = for_scoring(reference), for_scoring(hypothesis)
    if not reference:
        # Text-free image: readers mark "nothing legible" with an ellipsis ("…", "...") or other
        # punctuation. Only an output containing a letter or digit counts as reading text.
        return 0.0 if not re.search(r"\w", hypothesis) else 1.0
    return edit_distance(reference, hypothesis) / len(reference)
