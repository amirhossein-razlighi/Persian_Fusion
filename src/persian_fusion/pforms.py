"""Persian text -> Arabic Presentation Forms (one code point per letter *shape*).

Experiment E1 (docs/stage0/PLAN.md): the Qwen3-VL text encoder splits «کتابخانه» into 5 multi-letter BPE pieces
(ک|تاب|خ|ان|ه), so it never sees which letters, in which joined shape, the image must contain. Written in
presentation forms the same word is 8 tokens, one per letter-shape (ﻛ ﺘ ﺎ ﺑ ﺨ ﺎ ﻧ ﻪ). :func:`to_pforms` does the
Arabic joining (isolated / final / initial / medial, lam-alef ligatures) for the Persian alphabet. The output stays
in logical (reading) order; NFKC (``text.normalize``) folds it back to the plain letters.

Characters without a presentation form (digits, Latin, punctuation) pass through unchanged and break joining.
Combining marks (harakat, hamza above) are transparent: they stay attached and do not affect the letters' shapes.
ZWNJ breaks joining and is dropped, since the shapes on either side already show the break.
"""

from __future__ import annotations

import unicodedata

# letter -> (isolated, final, initial, medial); dual-joining letters have all four, right-joining letters two.
_FORMS: dict[str, tuple[int, ...]] = {
    "ء": (0xFE80,),
    "آ": (0xFE81, 0xFE82), "أ": (0xFE83, 0xFE84), "ؤ": (0xFE85, 0xFE86), "إ": (0xFE87, 0xFE88),
    "ئ": (0xFE89, 0xFE8A, 0xFE8B, 0xFE8C), "ا": (0xFE8D, 0xFE8E), "ب": (0xFE8F, 0xFE90, 0xFE91, 0xFE92),
    "ة": (0xFE93, 0xFE94), "ت": (0xFE95, 0xFE96, 0xFE97, 0xFE98), "ث": (0xFE99, 0xFE9A, 0xFE9B, 0xFE9C),
    "ج": (0xFE9D, 0xFE9E, 0xFE9F, 0xFEA0), "ح": (0xFEA1, 0xFEA2, 0xFEA3, 0xFEA4), "خ": (0xFEA5, 0xFEA6, 0xFEA7, 0xFEA8),
    "د": (0xFEA9, 0xFEAA), "ذ": (0xFEAB, 0xFEAC), "ر": (0xFEAD, 0xFEAE), "ز": (0xFEAF, 0xFEB0),
    "س": (0xFEB1, 0xFEB2, 0xFEB3, 0xFEB4), "ش": (0xFEB5, 0xFEB6, 0xFEB7, 0xFEB8), "ص": (0xFEB9, 0xFEBA, 0xFEBB, 0xFEBC),
    "ض": (0xFEBD, 0xFEBE, 0xFEBF, 0xFEC0), "ط": (0xFEC1, 0xFEC2, 0xFEC3, 0xFEC4), "ظ": (0xFEC5, 0xFEC6, 0xFEC7, 0xFEC8),
    "ع": (0xFEC9, 0xFECA, 0xFECB, 0xFECC), "غ": (0xFECD, 0xFECE, 0xFECF, 0xFED0), "ف": (0xFED1, 0xFED2, 0xFED3, 0xFED4),
    "ق": (0xFED5, 0xFED6, 0xFED7, 0xFED8), "ك": (0xFED9, 0xFEDA, 0xFEDB, 0xFEDC), "ل": (0xFEDD, 0xFEDE, 0xFEDF, 0xFEE0),
    "م": (0xFEE1, 0xFEE2, 0xFEE3, 0xFEE4), "ن": (0xFEE5, 0xFEE6, 0xFEE7, 0xFEE8), "ه": (0xFEE9, 0xFEEA, 0xFEEB, 0xFEEC),
    "و": (0xFEED, 0xFEEE), "ى": (0xFEEF, 0xFEF0), "ي": (0xFEF1, 0xFEF2, 0xFEF3, 0xFEF4),
    # Persian letters (Presentation Forms-A)
    "پ": (0xFB56, 0xFB57, 0xFB58, 0xFB59), "چ": (0xFB7A, 0xFB7B, 0xFB7C, 0xFB7D), "ژ": (0xFB8A, 0xFB8B),
    "ک": (0xFB8E, 0xFB8F, 0xFB90, 0xFB91), "گ": (0xFB92, 0xFB93, 0xFB94, 0xFB95), "ی": (0xFBFC, 0xFBFD, 0xFBFE, 0xFBFF),
}
# lam + alef variant -> (isolated, final) ligature
_LAM_ALEF = {"ا": (0xFEFB, 0xFEFC), "آ": (0xFEF5, 0xFEF6), "أ": (0xFEF7, 0xFEF8), "إ": (0xFEF9, 0xFEFA)}
ZWNJ, ZWJ = "‌", "‍"


def _dual(c: str) -> bool:
    return len(_FORMS.get(c, ())) == 4


def _transparent(c: str) -> bool:
    return unicodedata.category(c) == "Mn" or c == ZWJ


def to_pforms(text: str) -> str:
    """Return ``text`` with every Persian/Arabic letter replaced by its contextual presentation form."""
    chars = [c for c in text if c != ZWJ]
    # letters only (marks are transparent); remember each letter's index into ``chars``
    out: list[str] = []
    n = len(chars)

    def prev_letter(i: int) -> str | None:
        j = i - 1
        while j >= 0 and _transparent(chars[j]):
            j -= 1
        return chars[j] if j >= 0 else None

    def next_index(i: int) -> int | None:
        j = i + 1
        while j < n and _transparent(chars[j]):
            j += 1
        return j if j < n else None

    i = 0
    while i < n:
        c = chars[i]
        if c == ZWNJ:
            i += 1
            continue
        if c not in _FORMS:
            out.append(c)
            i += 1
            continue
        p = prev_letter(i)
        joins_prev = p is not None and _dual(p)  # previous letter connects forward to this one
        j = next_index(i)
        nxt = chars[j] if j is not None else None
        if c == "ل" and nxt in _LAM_ALEF:
            iso, fin = _LAM_ALEF[nxt]
            out.append(chr(fin if joins_prev else iso))
            out.extend(chars[i + 1:j])  # marks on the lam
            i = j + 1
            # marks on the alef stay after the ligature; a ligature never joins forward, so the next letter is
            # handled as following a right-joining letter (``prev_letter`` sees the alef)
            continue
        forms = _FORMS[c]
        joins_next = len(forms) == 4 and nxt is not None and nxt in _FORMS and nxt != "ء"  # hamza never joins
        if len(forms) == 1:
            k = 0
        elif joins_prev and joins_next:
            k = 3
        elif joins_prev:
            k = 1
        elif joins_next:
            k = 2
        else:
            k = 0
        out.append(chr(forms[k]))
        i += 1
    return "".join(out)


def pieces(text: str) -> list[str]:
    """Connected pieces (sub-words) of each word, in reading order: «کتابخانه» -> ['کتا', 'بخا', 'نه']."""
    res: list[str] = []
    for word in text.split():
        cur = ""
        for c in word:
            if c == ZWNJ:
                if cur:
                    res.append(cur); cur = ""
                continue
            cur += c
            if c in _FORMS and not _dual(c):
                res.append(cur); cur = ""
        if cur:
            res.append(cur)
    return res
