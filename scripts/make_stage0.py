"""Stage 0 data: plain Persian text, exact by construction (see docs/stage0/PLAN.md).

    python scripts/make_stage0.py vocab --parquet data/ext/garshasp/data/train-00000-of-00003.parquet --out data/stage0/vocab.json
    python scripts/make_stage0.py eval  --vocab data/stage0/vocab.json --out data/stage0/eval
    python scripts/make_stage0.py train --vocab data/stage0/vocab.json --backgrounds outputs/bg2/manifest.all.scored.pair.jsonl \
        --n 20000 --out data/stage0/train_v0

vocab
  Reads only the ``text`` column of a Garshasp Parquet shard (general Persian, not only poetry) and builds:
  words (2-10 Persian letters), phrases (2-3 consecutive words) and lines (5-8 consecutive words, <= 45 chars).
  Held out for evaluation, never used in training: ~5 % of distinct words (by a stable hash) and every phrase or line
  that comes from a held-out source row or contains a held-out word.
eval
  Fixed held-out prompts per tier (T1: 8 letters + 32 words, T2: 30 phrases, T3: 20 lines), in the training caption
  format, plus ``floor/``: perfect font renders of the same texts at the same size, for the OCR render floor (gate G0).
train
  Renders letters / words / phrases / lines with HarfBuzz in readable scripts (modern sans, Naskh, display), LARGE
  (word height 20-35 % of the canvas), on plain colours or light text-free paper backgrounds, ink with strong contrast,
  no texture or blur on the ink. Writes ``img/NNNNNN.png`` + ``.txt`` caption, ``masks/NNNNNN.png`` (exact text coverage,
  for text-region loss weighting) and ``train.jsonl``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

import numpy as np
from PIL import Image

from persian_fusion import fonts, render
from persian_fusion.pforms import to_pforms
from persian_fusion.text import normalize

LETTERS = list("ابپتثجچحخدذرزژسشصضطظعغفقکگلمنوهی")
_WORD = re.compile(r"^[آ-یپچژکگی‌]+$")
SCRIPTS = {  # style -> (caption phrase, weight); fonts come from persian_fusion.fonts
    "modern": ("a clean modern Persian typeface", 0.45),
    "naskh": ("clear Naskh script", 0.40),
    "display": ("bold Persian display lettering", 0.15),
}
TIER_KIND = {"letter": "letter", "word": "word", "phrase": "phrase", "line": "line of text"}
INKS_LIGHT_BG = {"black": (15, 15, 15), "dark blue": (20, 35, 90), "dark brown": (60, 35, 20), "dark red": (120, 20, 20)}
INKS_DARK_BG = {"white": (245, 245, 245), "gold": (210, 170, 80)}
PLAIN_BG = {"white": (252, 252, 250), "cream": (246, 238, 220), "light grey": (228, 228, 228), "pale blue": (222, 232, 244)}
DARK_BG = {"black": (18, 18, 20), "dark blue": (20, 30, 60), "dark green": (20, 50, 35)}


def _h(s: str, mod: int) -> int:
    return int(hashlib.md5(s.encode("utf-8")).hexdigest(), 16) % mod


def caption(tier: str, text: str, script: str, ink: str, bg: str) -> str:
    return (f"The Persian {TIER_KIND[tier]} «{text}» written in {SCRIPTS[script][0]}, in {ink} ink on {bg}. "
            f"Only this text, exactly as given, sharp and clearly legible, nothing else.")


def caption_pf(tier: str, text: str, script: str, ink: str, bg: str) -> str:
    """E1: the same caption plus the text in Arabic Presentation Forms, one token per letter-shape."""
    return (f"The Persian {TIER_KIND[tier]} «{text}» written in {SCRIPTS[script][0]}, in {ink} ink on {bg}. "
            f"Letter by letter, in its joined shapes: «{to_pforms(text)}». "
            f"Only this text, exactly as given, sharp and clearly legible, nothing else.")


def build_pseudo(args) -> None:
    """T0 probe: pseudo-words (random letters, 3-5 long, not in the vocabulary). An OCR reader's language prior
    cannot "correct" a misspelt pseudo-word into a real word, so T0 exact-match measures spelling, not guessing.
    Writes ``eval_pseudo.jsonl`` and ``floor_pseudo/`` (perfect renders + manifest) into ``--out``."""
    v = json.loads(Path(args.vocab).read_text())
    known = set(v["words_train"]) | set(v["words_eval"])
    rng = random.Random(4321)
    out = Path(args.out); (out / "floor_pseudo" / "img").mkdir(parents=True, exist_ok=True)
    prompts, floor, seen = [], [], set()
    while len(prompts) < args.n:
        w = "".join(rng.choice(LETTERS) for _ in range(rng.randint(3, 5)))
        if w in known or w in seen:
            continue
        seen.add(w)
        i = len(prompts); script = ["modern", "naskh", "display"][i % 3]
        r = _render(w, "word", script, 1024, 1024, random.Random(10_000 + i), [])
        if r is None:
            continue
        img, _, ink, bgname, fontfile = r
        pid = f"s0-T0-{i:03d}"
        cap = (f"The Persian letter sequence «{w}» written in {SCRIPTS[script][0]}, in {ink} ink on {bgname}. "
               f"Only this text, exactly as given, sharp and clearly legible, nothing else.")
        prompts.append({"id": pid, "family": "T0", "tier": "pseudo", "script": script, "text": w, "width": 1024,
                        "height": 1024, "prompt": cap})
        img.save(out / "floor_pseudo" / "img" / f"{pid}.png")
        floor.append({"id": pid, "style": "T0", "text": w, "image": f"img/{pid}.png", "font": fontfile})
    (out / "eval_pseudo.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in prompts), encoding="utf-8")
    (out / "floor_pseudo" / "manifest.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in floor), encoding="utf-8")
    print(f"{len(prompts)} T0 pseudo-word prompts -> {out}")


# E3 corruptions: letters that share a base shape and differ only in dots (in their joined forms)
DOT_FAMILIES = ["بپتثنی", "جچحخ", "دذ", "رزژ", "سش", "صض", "طظ", "عغ", "فق", "کگ"]
_FAMILY = {c: f for f in DOT_FAMILIES for c in f}


def corrupt(text: str, rng: random.Random) -> tuple[str, str]:
    """One plausible model error: a dot-family swap (most often), a dropped, doubled or inserted letter, or two
    swaps. Returns (corrupted text, kind); never returns the text unchanged."""
    idx = [i for i, c in enumerate(text) if c in _FAMILY]
    letters = [i for i, c in enumerate(text) if c in LETTERS]
    for _ in range(50):
        k = rng.choices(["dots", "dots2", "drop", "double", "insert"], weights=[0.5, 0.15, 0.12, 0.12, 0.11])[0]
        t = list(text)
        if k in ("dots", "dots2") and idx:
            for i in rng.sample(idx, min(len(idx), 1 if k == "dots" else 2)):
                t[i] = rng.choice([c for c in _FAMILY[t[i]] if c != t[i]])
        elif k == "drop" and len(letters) > 2:
            del t[rng.choice(letters)]
        elif k == "double" and letters:
            i = rng.choice(letters); t.insert(i, t[i])
        elif k == "insert" and letters:
            t.insert(rng.choice(letters), rng.choice(LETTERS))
        else:
            continue
        out = "".join(t)
        if out != text:
            return out, k
    return text[::-1] if text[::-1] != text else text + "ا", "fallback"


def build_e3(args) -> None:
    """E3 "image spell-checker" pairs: ``cond/NNNNNN.png`` = the text rendered with one plausible error,
    ``img/NNNNNN.png`` = the correct text, same font, ink, background and position seed; ``--identity`` share of
    pairs are already correct (the model must learn to leave correct text alone). Caption asks for the exact text."""
    v = json.loads(Path(args.vocab).read_text())
    rng = random.Random(args.seed)
    tiers = {"word": 0.5, "phrase": 0.35, "line": 0.15}
    pools = {"word": v["words_train"], "phrase": v["phrases_train"], "line": v["lines_train"]}
    out = Path(args.out)
    for d in ("img", "cond"):
        (out / d).mkdir(parents=True, exist_ok=True)
    rows = []
    while len(rows) < args.n:
        tier = rng.choices(list(tiers), weights=list(tiers.values()))[0]
        script = rng.choices(list(SCRIPTS), weights=[w for _, w in SCRIPTS.values()])[0]
        text = rng.choice(pools[tier])
        bad, kind = (text, "identity") if rng.random() < args.identity else corrupt(text, rng)
        W, H = _size(tier)
        seed = rng.randrange(1 << 30)
        a = _render(text, tier, script, W, H, random.Random(seed), [])
        b = _render(bad, tier, script, W, H, random.Random(seed), [])
        if a is None or b is None or a[4] != b[4]:
            continue
        n = len(rows); stem = f"{n:06d}"
        a[0].save(out / "img" / f"{stem}.png"); b[0].save(out / "cond" / f"{stem}.png")
        cap = (f"Correct the Persian text in this image so that it reads exactly «{text}». Keep the font, the ink "
               f"colour, the size, the position and the background unchanged, and change nothing else.")
        (out / "img" / f"{stem}.txt").write_text(cap, encoding="utf-8")
        rows.append({"id": f"e3-{stem}", "image": f"img/{stem}.png", "cond": f"cond/{stem}.png", "caption": cap,
                     "text": text, "bad": bad, "kind": kind, "tier": tier, "font_style": script, "font": a[4]})
    (out / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    from collections import Counter
    print(f"wrote {len(rows)} E3 pairs; kinds {dict(Counter(r['kind'] for r in rows))}; tiers {dict(Counter(r['tier'] for r in rows))}")


SCENES = [
    "A classroom: a teacher stands next to a whiteboard on which {q} is written in black marker; students sit at their desks.",
    "A highway billboard at dusk with cars passing below; the billboard shows the Persian text {q} in large bold letters.",
    "A small shop front on a Tehran street with a sign above the door that reads {q}.",
    "A city street with a blue street-name sign on a pole; the sign reads {q}.",
    "A hardcover book lying on a wooden table; its cover title reads {q}.",
    "A birthday cake on a table with {q} written on it in chocolate icing.",
    "A crowd on a street holding up a long cloth banner that reads {q}.",
    "A cafe chalkboard menu standing on the pavement with {q} written on it in white chalk.",
    "A white coffee mug on an office desk, printed with {q}.",
    "A neon sign glowing on a brick wall at night, spelling {q}.",
    "A delivery truck driving on a road with {q} painted on its side.",
    "A person wearing a plain white T-shirt printed with {q}.",
]


SCENES_TRAIN = SCENES + [
    "A restaurant menu board on a wall listing dishes, with the heading {q}.",
    "A road sign beside a highway exit that reads {q}.",
    "A smartphone lying on a table, its screen showing a message that reads {q}.",
    "A glass jar on a kitchen shelf with a paper label that reads {q}.",
    "A classroom wall poster with the title {q} in large letters.",
    "A train station departure board showing the destination {q}.",
    "A wooden door with a small brass plaque that reads {q}.",
    "A newspaper on a cafe table with the headline {q}.",
    "A greeting card on a table with {q} written on the front.",
    "A bus at a stop with the route sign {q} above its windshield.",
    "A paper shopping bag with the store name {q} printed on it.",
    "A laptop screen showing a presentation slide with the title {q}.",
    "A stone wall with a painted mural slogan reading {q}.",
    "A pharmacy shop window with a sticker that reads {q}.",
    "A notebook open on a desk with {q} handwritten neatly on the page.",
    "A movie theater marquee at night with the film title {q}.",
    "A wedding invitation card on lace with {q} printed in the middle.",
    "A taxi with a roof sign that reads {q}.",
    "A product box on a store shelf with the brand name {q}.",
    "A sports jersey hanging on a wall with {q} printed across the back.",
    "A street protest placard held up in a crowd reading {q}.",
    "A bakery storefront with a hanging wooden sign reading {q}.",
    "A conference stage with a large screen behind the speaker showing {q}.",
    "A metro station wall sign that reads {q}.",
    "A calendar on a wall with {q} written as the month's note.",
    "A children's book cover with the title {q} above a drawing of a garden.",
    "A billboard on a building roof in a busy square showing {q}.",
    "An office reception desk with a name sign reading {q}.",
]


def build_scene_train(args) -> None:
    """Checkpoint A scene data prompts (2026-12-04): SCENES_TRAIN x training vocabulary (never eval text), E1 captions.
    Writes --shards shard files scene_train_kk.pf.jsonl into --out (one shard = one GPU-job of generation)."""
    v = json.loads(Path(args.vocab).read_text())
    rng = random.Random(91)
    words = [w for w in v["words_train"] if 3 <= len(w) <= 9]
    phrases = [p for p in v["phrases_train"] if len(p) <= 22]
    pf_sentence = lambda t: f" Letter by letter, in its joined shapes: «{to_pforms(t)}»."  # noqa: E731
    rows = []
    for i in range(args.n):
        kind = "word" if rng.random() < 0.6 else "phrase"
        t = rng.choice(words if kind == "word" else phrases)
        tmpl = rng.choice(SCENES_TRAIN)
        prompt = tmpl.format(q=f"«{t}»") + " The text is Persian, written exactly as given." + pf_sentence(t)
        rows.append({"id": f"sct-{i:05d}", "family": "SC", "tier": kind, "text": t, "width": 1024, "height": 1024,
                     "prompt": prompt, "template": SCENES_TRAIN.index(tmpl)})
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    k = args.shards
    for j in range(k):
        (out / f"scene_train_{j:02d}.pf.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows[j::k]), encoding="utf-8")
    print(f"{len(rows)} scene prompts in {k} shards -> {out}")


def build_probes(args) -> None:
    """Training-free probes: (1) scene text, 24 prompts (12 scenes x one held-out word and one
    held-out phrase), (2) Nastaliq calligraphy, 16 prompts (8 words, 8 phrases); each in a plain and an E1
    (letter-shape) variant. Writes probe_scenes{,.pf}.jsonl and probe_nastaliq{,.pf}.jsonl into --out."""
    v = json.loads(Path(args.vocab).read_text())
    rng = random.Random(77)
    words = [w for w in rng.sample(v["words_eval"], 40) if 3 <= len(w) <= 8][:20]
    phrases = [p for p in rng.sample(v["phrases_eval"], 60) if len(p) <= 22][:20]
    pf_sentence = lambda t: f" Letter by letter, in its joined shapes: «{to_pforms(t)}»."  # noqa: E731
    out = Path(args.out)
    sc, sc_pf = [], []
    for i, tmpl in enumerate(SCENES):
        for kind, t in (("word", words[i]), ("phrase", phrases[i])):
            pid = f"sc-{i:02d}-{kind}"
            base = tmpl.format(q=f"«{t}»") + " The text is Persian, written exactly as given."
            row = {"id": pid, "family": "SC", "tier": kind, "text": t, "width": 1024, "height": 1024}
            sc.append({**row, "prompt": base}); sc_pf.append({**row, "prompt": base + pf_sentence(t)})
    na, na_pf = [], []
    for i, (kind, t) in enumerate([("word", w) for w in words[12:20]] + [("phrase", p) for p in phrases[12:20]]):
        pid = f"na-{i:02d}-{kind}"
        base = (f"The Persian {kind} «{t}» written in elegant Nastaliq calligraphy with a reed pen, black ink on "
                f"cream paper. Only this text, exactly as given, nothing else.")
        row = {"id": pid, "family": "NA", "tier": kind, "text": t, "width": 1024, "height": 1024}
        na.append({**row, "prompt": base}); na_pf.append({**row, "prompt": base + pf_sentence(t)})
    for name, rows in (("probe_scenes", sc), ("probe_scenes.pf", sc_pf), ("probe_nastaliq", na), ("probe_nastaliq.pf", na_pf)):
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(sc)} scene + {len(na)} nastaliq prompts (x2 variants) -> {out}")


def build_pfcaps(args) -> None:
    """Write E1 captions next to the plain ones: ``img/NNNNNN.pf.txt`` for a train dir (pick them with
    ``--caption_ext .pf.txt``) and ``eval_prompts.pf.jsonl`` for an eval dir."""
    d = Path(args.dir)
    if (d / "train.jsonl").exists():
        n = 0
        for r in map(json.loads, open(d / "train.jsonl", encoding="utf-8")):
            ink, bg = r["ink"], r["bg"]
            (d / r["image"]).with_suffix(".pf.txt").write_text(
                caption_pf(r["tier"], r["text"], r["font_style"], ink, bg), encoding="utf-8")
            n += 1
        print(f"{n} .pf.txt captions -> {d / 'img'}")
    for name in ("eval_prompts", "eval_pseudo"):
        if not (d / f"{name}.jsonl").exists():
            continue
        rows = []
        for r in map(json.loads, open(d / f"{name}.jsonl", encoding="utf-8")):
            plain = r["prompt"]
            r["prompt"] = plain.replace(" Only this text,", f" Letter by letter, in its joined shapes: «{to_pforms(r['text'])}». Only this text,", 1)
            assert r["prompt"] != plain, r["id"]
            rows.append(r)
        (d / f"{name}.pf.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(f"{len(rows)} E1 prompts -> {d / f'{name}.pf.jsonl'}")


def build_vocab(args) -> None:
    import pyarrow.parquet as pq
    rows = pq.read_table(args.parquet, columns=["text"]).column("text").to_pylist()
    from collections import Counter
    freq = Counter()
    for t in rows:
        freq.update(normalize(t or "", keep_diacritics=False).split()[1:-1])
    words_train, words_held, phrases, lines = set(), set(), {"train": set(), "eval": set()}, {"train": set(), "eval": set()}
    for i, t in enumerate(rows):
        t = normalize(t or "", keep_diacritics=False)
        # Garshasp strings are fixed-length windows cut out of longer text, so the first and last tokens are often
        # fragments («اسخگویی» from «پاسخگویی»): drop them
        toks = t.split()[1:-1]
        if not toks or not all(_WORD.match(w) for w in toks):
            continue  # only rows made purely of Persian words (no digits, Latin, punctuation)
        row_eval = _h(f"row{i}", 20) == 0
        if any(freq[w] < 3 for w in toks):
            continue  # one-off tokens are mostly typos / merged words («قیمتمصرف», «بیشترموارد»): skip the row
        for w in toks:
            if 2 <= len(w.replace("‌", "")) <= 10:
                (words_held if _h(w, 20) == 0 else words_train).add(w)
        split = "eval" if row_eval else "train"
        for n in (2, 3):
            for s in range(0, max(0, len(toks) - n + 1), n):
                phrases[split].add(" ".join(toks[s:s + n]))
        for n in (5, 6, 7, 8):
            if len(toks) >= n:
                ln = " ".join(toks[:n])
                if len(ln) <= 32:  # longer lines get too small to read at 1024 px (G0 preview, 2026-12-02)
                    lines[split].add(ln)
    held = words_held
    clean = lambda xs: sorted(x for x in xs if not (set(x.split()) & held))  # training never sees a held-out word
    out = {"letters": LETTERS, "words_train": sorted(words_train), "words_eval": sorted(held),
           "phrases_train": clean(phrases["train"]), "phrases_eval": sorted(phrases["eval"] - phrases["train"]),
           "lines_train": clean(lines["train"]), "lines_eval": sorted(lines["eval"] - lines["train"])}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False))
    print({k: len(v) for k, v in out.items()}, f"from {len(rows)} rows")


LAYOUT = "random"  # "random": anywhere, sizes below; "centered": large and centred (pilot D, 2026-12-03)


def _fit(mask: np.ndarray, W: int, H: int, tier: str, rng: random.Random) -> tuple[np.ndarray, int, int]:
    """Scale the text mask to be LARGE: target line height a fraction of the canvas, width capped at 85 %.
    With LAYOUT = "centered" the text is larger and centred (jitter +-3 %): pilot C placed words small, in a
    corner or partly off the image, because random positions taught it to guess."""
    if LAYOUT == "centered":
        frac = {"letter": (0.45, 0.55), "word": (0.35, 0.50), "phrase": (0.22, 0.30), "line": (0.14, 0.18)}[tier]
    else:
        frac = {"letter": (0.30, 0.45), "word": (0.20, 0.35), "phrase": (0.14, 0.22), "line": (0.11, 0.16)}[tier]
    s = rng.uniform(*frac) * H / mask.shape[0]
    s = min(s, (0.92 if tier == "line" else 0.85) * W / mask.shape[1])
    w, h = max(1, int(mask.shape[1] * s)), max(1, int(mask.shape[0] * s))
    m = np.asarray(Image.fromarray(mask).resize((w, h), Image.Resampling.LANCZOS))
    if LAYOUT == "centered":
        x = int((W - w) / 2 + rng.uniform(-0.03, 0.03) * W)
        y = int((H - h) / 2 + rng.uniform(-0.03, 0.03) * H)
        return m, max(0, min(x, W - w)), max(0, min(y, H - h))
    x = rng.randint(int(0.06 * W), max(int(0.06 * W), W - w - int(0.06 * W)))
    y = rng.randint(int(0.08 * H), max(int(0.08 * H), H - h - int(0.08 * H)))
    return m, x, y


def _canvas(W: int, H: int, rng: random.Random, papers: list) -> tuple[Image.Image, str, dict]:
    r = rng.random()
    if r < 0.15:
        name, rgb = rng.choice(list(DARK_BG.items()))
        return Image.new("RGB", (W, H), rgb), f"a plain {name} background", INKS_DARK_BG
    if r < 0.55 or not papers:
        name, rgb = rng.choice(list(PLAIN_BG.items()))
        return Image.new("RGB", (W, H), rgb), f"a plain {name} background", INKS_LIGHT_BG
    p = rng.choice(papers)
    im = Image.open(p).convert("RGB")
    sc = max(W / im.width, H / im.height)
    im = im.resize((int(im.width * sc) + 1, int(im.height * sc) + 1))
    x, y = rng.randint(0, im.width - W), rng.randint(0, im.height - H)
    return im.crop((x, y, x + W, y + H)), "light paper", INKS_LIGHT_BG


def _font(script: str, rng: random.Random):
    specs = [s for s in fonts.FONTS[script] if fonts.find(s)]
    s = rng.choice(specs)
    return fonts.ResolvedFont(s, fonts.find(s))


def _render(text: str, tier: str, script: str, W: int, H: int, rng: random.Random, papers: list):
    font = _font(script, rng)
    if render.missing_chars(text, font):
        return None
    mask = render.render_mask(text, script, size=200, layout="stack", font=font)
    bg, bgname, inks = _canvas(W, H, rng, papers)
    m, x, y = _fit(mask, W, H, tier, rng)
    ink_name, ink = rng.choice(list(inks.items()))
    a = (np.asarray(m, np.float32) / 255.0)[..., None]
    out = np.asarray(bg, np.float32).copy()
    reg = out[y:y + m.shape[0], x:x + m.shape[1]]
    a = a[: reg.shape[0], : reg.shape[1]]
    reg[:] = reg * (1 - a) + np.array(ink, np.float32) * a
    full = np.zeros((H, W), np.uint8)
    full[y:y + a.shape[0], x:x + a.shape[1]] = (a[..., 0] * 255).astype(np.uint8)
    return Image.fromarray(out.clip(0, 255).astype(np.uint8)), Image.fromarray(full), ink_name, bgname, font.spec.filename


def _size(tier: str) -> tuple[int, int]:
    return (1152, 768) if tier == "line" else (1024, 1024)  # (W, H); long lines get the wide bucket


def build_eval(args) -> None:
    v = json.loads(Path(args.vocab).read_text())
    rng = random.Random(1234)
    pick = [("letter", t) for t in rng.sample(v["letters"], 8)] + [("word", t) for t in rng.sample(v["words_eval"], 32)] \
        + [("phrase", t) for t in rng.sample(v["phrases_eval"], 30)] + [("line", t) for t in rng.sample(v["lines_eval"], 20)]
    out = Path(args.out); (out / "floor" / "img").mkdir(parents=True, exist_ok=True)
    prompts, floor = [], []
    for i, (tier, text) in enumerate(pick):
        script = ["modern", "naskh", "display"][i % 3] if tier != "line" else ["modern", "naskh"][i % 2]
        W, H = _size(tier)
        r = None
        while r is None:
            r = _render(text, tier, script, W, H, random.Random(i), [])
            if r is None:
                script = "modern"
        img, _, ink, bgname, fontfile = r
        t = {"letter": "T1", "word": "T1", "phrase": "T2", "line": "T3"}[tier]
        pid = f"s0-{t}-{i:03d}"
        prompts.append({"id": pid, "family": t, "tier": tier, "script": script, "text": text, "width": W, "height": H,
                        "prompt": caption(tier, text, script, ink, bgname)})
        img.save(out / "floor" / "img" / f"{pid}.png")
        floor.append({"id": pid, "style": t, "text": text, "image": f"img/{pid}.png", "font": fontfile})
    (out / "eval_prompts.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in prompts))
    (out / "floor" / "manifest.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in floor))
    from collections import Counter
    print(f"{len(prompts)} eval prompts {dict(Counter(p['family'] for p in prompts))} -> {out}")


def build_train(args) -> None:
    v = json.loads(Path(args.vocab).read_text())
    rng = random.Random(args.seed)
    papers = []
    if args.backgrounds:
        mp = Path(args.backgrounds)
        # flat, frame-filling sheets only (v1 plain prompts); the newer "plain" prompts include scenes (a sheet on a
        # wall, a card on a desk) where text can land off the paper (G0 preview, 2026-12-02)
        papers = [mp.parent / r["image"] for r in map(json.loads, open(mp))
                  if r.get("cer", 1) == 0 and r.get("style") == "plain" and r.get("prompt_id", "") in args.paper_prompts]
    global LAYOUT
    LAYOUT = args.layout
    tiers = {"letter": 0.08, "word": 0.47, "phrase": 0.30, "line": 0.15}
    if args.no_letters:
        tiers.pop("letter")
    pools = {"letter": v["letters"], "word": v["words_train"], "phrase": v["phrases_train"], "line": v["lines_train"]}
    out = Path(args.out)
    for d in ("img", "masks"):
        (out / d).mkdir(parents=True, exist_ok=True)
    rows, skipped = [], 0
    while len(rows) < args.n:
        tier = rng.choices(list(tiers), weights=list(tiers.values()))[0]
        script = rng.choices(list(SCRIPTS), weights=[w for _, w in SCRIPTS.values()])[0]
        text = rng.choice(pools[tier])
        W, H = _size(tier)
        r = _render(text, tier, script, W, H, rng, papers)
        if r is None:
            skipped += 1
            continue
        img, m, ink, bgname, fontfile = r
        n = len(rows); stem = f"{n:06d}"
        img.save(out / "img" / f"{stem}.png"); m.save(out / "masks" / f"{stem}.png")
        cap = caption(tier, text, script, ink, bgname)
        (out / "img" / f"{stem}.txt").write_text(cap, encoding="utf-8")
        rows.append({"id": f"s0-{stem}", "image": f"img/{stem}.png", "mask": f"masks/{stem}.png", "caption": cap,
                     "text": text, "tier": tier, "style": tier, "font_style": script, "font": fontfile, "ink": ink, "bg": bgname})
        if len(rows) % 2000 == 0:
            print(f"{len(rows)}/{args.n}", flush=True)
    (out / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    from collections import Counter
    print(f"wrote {len(rows)} ({skipped} skipped for missing glyphs); tiers {dict(Counter(r['tier'] for r in rows))}; "
          f"scripts {dict(Counter(r['font_style'] for r in rows))}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("vocab"); a.add_argument("--parquet", required=True); a.add_argument("--out", required=True)
    b = sp.add_parser("eval"); b.add_argument("--vocab", required=True); b.add_argument("--out", required=True)
    c = sp.add_parser("train"); c.add_argument("--vocab", required=True); c.add_argument("--backgrounds", default=None)
    c.add_argument("--paper-prompts", nargs="*", default=["bg-plain-1", "bg-plain-2", "bg-plain-3"])  # plain-0: sheet smaller than the frame
    c.add_argument("--n", type=int, default=20000); c.add_argument("--seed", type=int, default=0); c.add_argument("--out", required=True)
    c.add_argument("--layout", choices=["random", "centered"], default="random")
    c.add_argument("--no-letters", action="store_true")
    f = sp.add_parser("pseudo"); f.add_argument("--vocab", required=True); f.add_argument("--out", required=True)
    f.add_argument("--n", type=int, default=24)
    g = sp.add_parser("e3"); g.add_argument("--vocab", required=True); g.add_argument("--out", required=True)
    g.add_argument("--n", type=int, default=5000); g.add_argument("--seed", type=int, default=0)
    g.add_argument("--identity", type=float, default=0.15)
    i = sp.add_parser("scenetrain"); i.add_argument("--vocab", required=True); i.add_argument("--out", required=True)
    i.add_argument("--n", type=int, default=6000); i.add_argument("--shards", type=int, default=20)
    h = sp.add_parser("probes"); h.add_argument("--vocab", required=True); h.add_argument("--out", required=True)
    e = sp.add_parser("pfcaps"); e.add_argument("dir", help="a train dir (train.jsonl) or the eval dir (eval_prompts.jsonl)")
    args = ap.parse_args()
    {"vocab": build_vocab, "eval": build_eval, "train": build_train, "pfcaps": build_pfcaps, "pseudo": build_pseudo, "e3": build_e3, "probes": build_probes, "scenetrain": build_scene_train}[args.cmd](args)


if __name__ == "__main__":
    main()
