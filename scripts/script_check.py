"""Script compliance: which script is an image's main calligraphy in? (VLM, label likelihood)

    python scripts/script_check.py M1.jsonl [M2.jsonl ...] [--model-id Qwen/Qwen3-VL-8B-Instruct]
    python scripts/script_check.py synth_v1/sample200.scored.pair.jsonl --control   # accuracy vs font_style

For each manifest writes ``<manifest>.script.jsonl`` (rows plus ``script_pred`` and per-label log-likelihoods).
The model is not asked to generate: a free answer collapsed to "Nastaliq" for every image (2026-12-01, all
200 synth renders incl. 53 non-Nastaliq). Instead the question describes each script's look, and every label
is scored as the answer by teacher forcing (sum of token log-probs); the most likely label wins. ``--control``
treats ``style`` as the true script (synth renders: style = font style) and prints accuracy and a confusion
table, which is the check that the classifier works before its answers are trusted.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from persian_fusion import manifest
from persian_fusion.ocr import VLMOCR

LABELS = {
    "Nastaliq": "nastaliq", "Naskh": "naskh", "Thuluth": "thuluth", "Kufic": "kufic",
    "Shekasteh": "shekasteh", "Ruqaa": "ruqaa", "Typeface": "typeface", "None": "none",
}
QUESTION = (
    "Classify the script of the main Persian/Arabic writing in this image. Options:\n"
    "Nastaliq: hanging, slanted script; words slope down to the left, long flat horizontal strokes, "
    "letters stacked on a diagonal, very uneven stroke width.\n"
    "Naskh: upright, compact, rounded script sitting on a straight horizontal baseline, even letter sizes.\n"
    "Thuluth: large, tall, ornate script with long vertical strokes and sweeping curves, often overlapping.\n"
    "Kufic: angular, geometric script with straight lines and right angles.\n"
    "Shekasteh: fast cursive, broken, heavily joined Nastaliq-like script, hard to read.\n"
    "Ruqaa: small, simple, quick everyday script with short strokes, slightly slanted, few curves.\n"
    "Typeface: uniform machine-printed or digital font, every repeated letter identical, no calligraphic "
    "variation.\n"
    "None: there is no writing.\n"
    "Answer with the option name only."
)
# true font styles of the synth renders -> expected label
CONTROL_MAP = {"nastaliq": "nastaliq", "naskh": "naskh", "ruqaa": "ruqaa", "kufi": "kufic",
               "display": None, "modern": "typeface"}


class LabelScorer:
    def __init__(self, model_id: str):
        self.v = VLMOCR(model_id=model_id, prompt=QUESTION, max_new_tokens=1)
        self.torch = self.v.torch

    def __call__(self, image: Image.Image) -> dict[str, float]:
        proc, model, torch = self.v.processor, self.v.model, self.torch
        msgs = [{"role": "user", "content": [{"type": "image", "image": image.convert("RGB")},
                                             {"type": "text", "text": QUESTION}]}]
        base = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                        return_tensors="pt").to(model.device)
        n0 = base["input_ids"].shape[1]
        scores = {}
        with torch.inference_mode():
            for name, lab in LABELS.items():
                # one forward over [prompt, label]; the label's tokens are scored by teacher forcing
                ids = proc.tokenizer(name, add_special_tokens=False, return_tensors="pt")["input_ids"].to(model.device)
                inp = dict(base)
                # every per-token tensor grows with the label: attention_mask with 1s, the rest
                # (e.g. Qwen3-VL's mm_token_type_ids, 0 = text) with 0s
                for k, v in base.items():
                    if hasattr(v, "dim") and v.dim() == 2 and v.shape == base["input_ids"].shape:
                        fill = ids if k == "input_ids" else (torch.ones_like(ids) if k == "attention_mask"
                                                             else torch.zeros_like(ids))
                        inp[k] = torch.cat([v, fill.to(v.dtype)], 1)
                logits = model(**inp).logits[0, n0 - 1 : -1].float().log_softmax(-1)
                scores[lab] = sum(logits[i, ids[0, i]].item() for i in range(ids.shape[1]))
        return scores


class ExemplarScorer:
    """Reference images in the prompt: A=Nastaliq, B=Naskh, C=Ruqaa, D=Kufic, then the query image; the
    answer letters (single tokens) are scored by likelihood. VLMs compare images better than they name scripts."""

    LETTERS = {"A": "nastaliq", "B": "naskh", "C": "ruqaa", "D": "kufic", "E": "none"}

    def __init__(self, model_id: str, exemplars: dict[str, Image.Image]):
        self.v = VLMOCR(model_id=model_id, prompt="", max_new_tokens=1)
        self.ex = exemplars

    def __call__(self, image: Image.Image) -> dict[str, float]:
        proc, model, torch = self.v.processor, self.v.model, self.v.torch
        content = []
        for letter, lab in list(self.LETTERS.items())[:4]:
            content += [{"type": "text", "text": f"Example {letter}:"}, {"type": "image", "image": self.ex[lab]}]
        content += [{"type": "text", "text": "Query image:"}, {"type": "image", "image": image.convert("RGB")},
                    {"type": "text", "text": "Which example (A, B, C or D) is the query image's calligraphy written in "
                                             "the same script as? Answer E if the query image has no writing. "
                                             "Answer with one letter."}]
        inp = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=True,
                                       add_generation_prompt=True, return_dict=True, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            lp = model(**inp).logits[0, -1].float().log_softmax(-1)
        out = {}
        for letter, lab in self.LETTERS.items():
            tid = proc.tokenizer(letter, add_special_tokens=False)["input_ids"][0]
            out[lab] = lp[tid].item()
        return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("manifests", nargs="+")
    ap.add_argument("--model-id", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--control", action="store_true", help="report accuracy vs style (synth renders)")
    ap.add_argument("--exemplars", default=None,
                    help="synth train.jsonl to draw one reference image per script from (A-D prompt mode)")
    args = ap.parse_args()
    if args.exemplars:
        ep = Path(args.exemplars)
        ex = {}
        for r in manifest.read(ep):
            lab = {"kufi": "kufic"}.get(r["font_style"], r["font_style"])
            if lab in ("nastaliq", "naskh", "ruqaa", "kufic") and lab not in ex and r["layout"] in ("misra", "beyt"):
                ex[lab] = Image.open(ep.parent / r["image"]).convert("RGB")
        scorer = ExemplarScorer(args.model_id, ex)
    else:
        scorer = LabelScorer(args.model_id)
    for m in args.manifests:
        src = Path(m)
        rows = list(manifest.read(src))
        for r in rows:
            s = scorer(Image.open(src.parent / r["image"]))
            r["script_ll"] = {k: round(v, 3) for k, v in s.items()}
            r["script_pred"] = max(s, key=s.get)
        dest = src.with_name(src.name.replace(".jsonl", ".script.jsonl"))
        manifest.write(dest, rows)
        print(f"{dest}: {dict(Counter(r['script_pred'] for r in rows))}")
        if args.control:
            conf, ok, n = defaultdict(Counter), 0, 0
            for r in rows:
                want = CONTROL_MAP.get(r.get("style"))
                conf[r.get("style")][r["script_pred"]] += 1
                if want:
                    n += 1; ok += r["script_pred"] == want
            print(f"control accuracy {ok}/{n} = {ok / max(1, n):.2f} (display excluded)")
            for k, c in sorted(conf.items()):
                print(f"  true {k:<9} -> {dict(c)}")


if __name__ == "__main__":
    main()
