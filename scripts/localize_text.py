"""Stage 5: real (calligraphy crop, exact text) pairs from Ganjoor manuscript pages.

    python scripts/localize_text.py PAGES.jsonl --kinds artifact_kinds.jsonl --n 20 --out data/real_lines/proto

Each page record already lists the full text of the poems on it (``poems[].couplets``). So:
1. detect: Qwen2.5-VL-7B grounding returns a box per line of writing (one misra per box in most layouts);
2. read: the OCR pair reads each crop (best reader, prompt v3);
3. match: each reading is compared (``text.cer``) with every misra of the page's poems. The best match is kept if
   its CER is <= ``--max-cer``, and the crop is labelled with the exact Ganjoor misra (not the OCR reading).
Writes ``crops/*.png``, ``pairs.jsonl`` (crop, text, cer, page, box) and ``boxes/*.jpg`` (each page with its
boxes drawn, kept crops green, dropped red) for checking by eye.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from PIL import Image, ImageDraw

from persian_fusion import manifest
from persian_fusion.ocr import VLMOCR
from persian_fusion.text import cer, cer_any_order, normalize

DETECT_PROMPT = (
    "This is a page of a Persian manuscript. Locate every line of handwritten text on the page (each half-verse "
    "written as one line, including lines in side-by-side columns and diagonal lines in the margins). "
    'Output a JSON list, one entry per line: [{"bbox_2d": [x1, y1, x2, y2], "label": "line"}, ...]. '
    "Do not include headings in a different colour, decorations, page numbers or catchwords."
)


def _runs(mask, min_len: int, min_gap: int) -> list[tuple[int, int]]:
    """Runs of True in a 1-D mask, merging gaps shorter than ``min_gap`` and dropping runs shorter than ``min_len``."""
    import numpy as np
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    runs, s, p = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - p > min_gap:
            runs.append((s, p + 1)); s = i
        p = i
    runs.append((s, p + 1))
    return [(a, b) for a, b in runs if b - a >= min_len]


def detect_classical(page: Image.Image) -> list[tuple[int, int, int, int]]:
    """Line boxes from ink projection profiles: ink = pixels clearly darker than the local paper and not strongly
    coloured (drops red/blue/gold rulings and paint); text columns = runs of the vertical profile; lines = runs of
    each column's horizontal profile. Fits the ruled-column layout of most pages; margins and diagonals are left
    to the matcher to reject."""
    import numpy as np
    from PIL import ImageFilter
    W, H = page.size
    g = np.asarray(page.convert("L"), np.float32)
    bg = np.asarray(page.convert("L").filter(ImageFilter.GaussianBlur(radius=max(W, H) // 40)), np.float32)
    hsv = np.asarray(page.convert("HSV"), np.float32) / 255.0
    ink = (g < 0.72 * bg) & ~((hsv[..., 1] > 0.40) & (hsv[..., 2] > 0.25))
    x0, x1, y0, y1 = int(0.04 * W), int(0.96 * W), int(0.04 * H), int(0.96 * H)
    ink[:y0], ink[y1:], ink[:, :x0], ink[:, x1:] = False, False, False, False
    # 1. line bands over the whole text area (rows follow the text well on ruled pages)
    sm = np.convolve(ink.mean(1), np.ones(5) / 5, "same")
    thr = 0.35 * np.percentile(sm[y0:y1], 90)
    bands = _runs(sm > thr, min_len=int(0.012 * H), min_gap=int(0.004 * H))
    if not bands:
        return []
    med = float(np.median([e - s for s, e in bands]))
    boxes = []
    for s, e in bands:
        if not 0.45 * med <= e - s <= 2.2 * med:
            continue
        # 2. split each band at the column gaps: within one line, the gap between columns is much wider than
        #    word spacing, so runs of the band's own vertical ink profile are the per-column misras
        col = ink[s:e].mean(0)
        col = np.where(col > 0.75, 0.0, col)  # vertical rulings: inked over (nearly) the whole band height
        vp = np.convolve(col, np.ones(5) / 5, "same") > 0.02
        for a, b in _runs(vp, min_len=int(0.05 * W), min_gap=int(max(0.02 * W, 1.2 * (e - s)))):
            boxes.append((int(a), int(s), int(b), int(e)))
    return boxes


def detect(vlm: VLMOCR, page: Image.Image, coords: str = "abs") -> list[tuple[int, int, int, int]]:
    """Boxes in ``page`` pixel coordinates. Qwen2.5-VL returns absolute coordinates in the resized image the
    processor fed it (``coords='abs'``, scaled back with the processor's grid size); Qwen3-VL returns 0-1000
    relative coordinates (``coords='rel1000'``)."""
    proc, model, torch = vlm.processor, vlm.model, vlm.torch
    msgs = [{"role": "user", "content": [{"type": "image", "image": page}, {"type": "text", "text": DETECT_PROMPT}]}]
    inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                   return_tensors="pt").to(model.device)
    with torch.inference_mode():
        out = model.generate(**inp, max_new_tokens=2048, do_sample=False)
    txt = proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    t, h, w = inp["image_grid_thw"][0].tolist()
    patch = getattr(proc.image_processor, "patch_size", 14)
    rw, rh = (w * patch, h * patch) if coords == "abs" else (1000, 1000)  # frame of the returned coordinates
    sx, sy = page.width / rw, page.height / rh
    boxes, outside = [], 0
    for m in re.finditer(r"\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]", txt):
        x1, y1, x2, y2 = (int(v) for v in m.groups())
        if x2 > rw + 2 or y2 > rh + 2:
            outside += 1
        # clamp to the page: the model sometimes runs a box past the image edge
        x1, x2 = max(0, min(x1, rw)), max(0, min(x2, rw))
        y1, y2 = max(0, min(y1, rh)), max(0, min(y2, rh))
        if x2 - x1 > 8 and y2 - y1 > 4:
            boxes.append((int(x1 * sx), int(y1 * sy), int(x2 * sx), int(y2 * sy)))
    detect.last = {"raw": txt, "resized": [rw, rh], "outside": outside}
    return boxes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pages", help="page manifest (image, artifact, poems)")
    ap.add_argument("--kinds", required=True, help="artifact_kinds.jsonl: only handwritten artifacts are used")
    ap.add_argument("--n", type=int, default=20, help="pages to process (spread over artifacts); 0 = all")
    ap.add_argument("--artifacts", nargs="*", default=None, help="only these artifacts")
    ap.add_argument("--shard", type=int, default=0, help="this job's shard (0-based) of the page list")
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--max-minutes", type=float, default=48.0,
                    help="stop reading pages after this much wall time and write what is done")
    ap.add_argument("--max-side", type=int, default=1600)
    ap.add_argument("--max-cer", type=float, default=0.25, help="accept outright at or below this CER")
    ap.add_argument("--max-cer-unique", type=float, default=0.5,
                    help="also accept up to this CER when the best misra beats the second best by --margin")
    ap.add_argument("--margin", type=float, default=0.15)
    ap.add_argument("--skip-artifacts", nargs="*", default=["golestan", "sharhe"],
                    help="artifact-name prefixes to skip (mostly prose: their page records only list the verses)")
    ap.add_argument("--detector", default="classical",
                    help="'classical' (ink projection profiles) or a VLM id (Qwen2.5-VL: --coords abs; Qwen3-VL: rel1000)")
    ap.add_argument("--coords", default="abs", choices=["abs", "rel1000"])
    ap.add_argument("--readers", nargs="+", default=["Qwen/Qwen3-VL-8B-Instruct", "Qwen/Qwen2.5-VL-7B-Instruct"])
    ap.add_argument("--retrieve", default=None,
                    help="texts.jsonl: for pages without linked poems, find the poems from the line readings "
                         "(persian_fusion.retrieve) and match against those; also accepts pages of any artifact kind")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    kinds = {json.loads(l)["artifact"]: json.loads(l)["kind"] for l in open(args.kinds)}
    src = Path(args.pages)
    pages = [r for r in manifest.read(src)
             if (args.retrieve or (kinds.get(r.get("artifact")) == "handwritten" and r.get("poems")))
             and not any(r["artifact"].startswith(x) for x in args.skip_artifacts)
             and (args.artifacts is None or r["artifact"] in args.artifacts)]
    by_art: dict[str, list] = {}
    for r in pages:
        by_art.setdefault(r["artifact"], []).append(r)
    pick, i = [], 0
    limit = args.n if args.n > 0 else len(pages)
    while len(pick) < limit and any(by_art.values()):  # round-robin over artifacts for variety
        arts = [a for a in sorted(by_art) if by_art[a]]
        r = by_art[arts[i % len(arts)]].pop(len(by_art[arts[i % len(arts)]]) // 2)
        pick.append(r); i += 1
    pick = pick[args.shard::args.nshards]  # deterministic shard of the (deterministic) page order
    out = Path(args.out)
    sfx = f"_shard{args.shard}" if args.nshards > 1 else ""
    for d in ("crops", "boxes"):
        (out / d).mkdir(parents=True, exist_ok=True)

    import torch
    # cuDNN SDPA re-plans for every new sequence length, i.e. every decoding step (one page took
    # ~12 min, ~1-2 tokens/s). Flash / mem-efficient kernels compute the same attention without per-shape planning.
    torch.backends.cuda.enable_cudnn_sdp(False)
    classical = args.detector == "classical"
    det = None if classical else VLMOCR(model_id=args.detector, prompt=DETECT_PROMPT)
    found = []
    for r in pick:
        page = Image.open(src.parent / r["image"]).convert("RGB")
        page.thumbnail((args.max_side, args.max_side))
        if classical:
            found.append((r, page, detect_classical(page)))
            print(f"{r['id']}: {len(found[-1][2])} boxes", flush=True)
            continue
        found.append((r, page, detect(det, page, args.coords)))
        (out / "raw").mkdir(exist_ok=True)
        (out / "raw" / f"{r['id']}.json").write_text(json.dumps({**detect.last, "boxes": found[-1][2],
                                                                 "page_size": page.size}, ensure_ascii=False))
        print(f"{r['id']}: {len(found[-1][2])} boxes ({detect.last['outside']} past the edge, clamped)", flush=True)
    if det is not None:
        del det
        import gc
        gc.collect(); torch.cuda.empty_cache()

    import time
    t_start = time.time()
    readers = [VLMOCR(model_id=m, prompt="v3") for m in args.readers]
    index = None
    if args.retrieve:
        from persian_fusion.retrieve import PoemIndex
        index = PoemIndex.from_jsonl(args.retrieve)
    pairs, all_best = [], []
    done_pages = 0
    for r, page, boxes in found:
        if time.time() - t_start > args.max_minutes * 60:
            print(f"time budget ({args.max_minutes} min) reached after {done_pages}/{len(found)} pages; "
                  f"writing partial results", flush=True)
            break
        full = Image.open(src.parent / r["image"]).convert("RGB")
        f = full.width / page.width
        crops, all_reads = [], []
        for b in boxes:
            # crop from the full-resolution scan: on the 1600 px detection copy, letters of a 4-column page are only
            # ~10-15 px tall and the readers return "…" (stage 5 run 3: median best CER 0.75-1.0 on such pages)
            pad = int(0.15 * (b[3] - b[1]))
            crop = full.crop((max(0, int((b[0] - pad) * f)), max(0, int((b[1] - pad) * f)),
                              min(full.width, int((b[2] + pad) * f)), min(full.height, int((b[3] + pad) * f))))
            crop.thumbnail((1600, 400))  # keep reader cost bounded; a misra line is wide and short
            crops.append(crop); all_reads.append([rd(crop) for rd in readers])
        if not r.get("poems") and index is not None:
            r["poems"] = index.poems_for([t for rs in all_reads for t in rs], top=3)
            print(f"{r['id']}: retrieved {[(p['url'], p['votes']) for p in r['poems']]}", flush=True)
        misras = [normalize(m, keep_diacritics=False) for p in r["poems"] for c in p.get("couplets", []) for m in c if m]
        # whole couplets too: on two-column pages with a narrow gutter one box holds both half-lines
        # (right then left), so the reading only matches the couplet (order-insensitive CER, label "m1\nm2")
        couplets = ["\n".join(normalize(m, keep_diacritics=False) for m in c[:2])
                    for p in r["poems"] for c in p.get("couplets", []) if len(c) >= 2 and all(c[:2])]
        vis = page.copy(); dv = ImageDraw.Draw(vis)
        for k, b in enumerate(boxes):
            crop, reads = crops[k], all_reads[k]
            # best and second-best distinct misra over all readers
            per = {}
            for rd_txt in reads:
                for m in misras:
                    c = cer(m, rd_txt)
                    if m not in per or c < per[m][0]:
                        per[m] = (c, m, rd_txt)
                for m in couplets:
                    c = cer_any_order(m, rd_txt)
                    if m not in per or c < per[m][0]:
                        per[m] = (c, m, rd_txt)
            ranked = sorted(per.values())
            best = ranked[0] if ranked else None
            second = ranked[1][0] if len(ranked) > 1 else 1.0
            if best is not None:
                all_best.append({"page": r["id"], "k": k, "cer": round(best[0], 3), "second": round(second, 3),
                                 "ocr": best[2], "reads": reads, "match": best[1]})
            keep = best is not None and (best[0] <= args.max_cer or
                                         (best[0] <= args.max_cer_unique and second - best[0] >= args.margin))
            dv.rectangle(b, outline=(0, 170, 0) if keep else (220, 0, 0), width=3)
            if keep:
                name = f"crops/{r['id']}_{k:02d}.png"
                crop.save(out / name)
                pairs.append({"crop": name, "text": best[1], "cer": round(best[0], 3), "second": round(second, 3), "ocr": best[2],
                              "page": r["id"], "artifact": r["artifact"], "box": b})
        vis.thumbnail((1000, 1000)); vis.save(out / f"boxes/{r['id']}.jpg", quality=80)
        print(f"{r['id']}: kept {sum(p['page'] == r['id'] for p in pairs)}/{len(boxes)}", flush=True)
        done_pages += 1
        if done_pages % 10 == 0:  # partial results, in case the job is killed anyway
            manifest.write(out / f"pairs{sfx}.partial.jsonl", pairs)
    manifest.write(out / f"pairs{sfx}.jsonl", pairs)
    manifest.write(out / f"all_best{sfx}.jsonl", all_best)  # every crop's best match, to choose --max-cer from
    import numpy as np
    if all_best:
        c = np.array([b["cer"] for b in all_best])
        print("best-match CER over all crops: " + ", ".join(f"<= {t}: {(c <= t).mean():.0%}" for t in (0.1, 0.25, 0.4, 0.5, 0.6)))
    nb = sum(len(b) for _, _, b in found)
    print(f"{len(pick)} pages, {nb} boxes, {len(pairs)} pairs kept (CER <= {args.max_cer}, or <= "
          f"{args.max_cer_unique} with margin >= {args.margin})")


if __name__ == "__main__":
    main()
