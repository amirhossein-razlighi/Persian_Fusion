"""Text-to-image generation with any diffusers pipeline -> images + manifest.

    python scripts/generate.py --model Qwen/Qwen-Image-2512 \
        --prompts data/bench_prompts.jsonl --seeds 0 1 --out outputs/bench/qwen-image-2512

The manifest (``<out>/manifest.jsonl``) carries each prompt's ``text`` (what
should be legible) and ``family`` as ``style``, so ``score.py`` reports CER
per family. Weights load from the local HF cache.

Per-model sampling defaults live in ``PRESETS``. They must match each model
card; override any of them with ``--set key=value`` (e.g. ``--set
num_inference_steps=30 --set true_cfg_scale=4``). Keys the pipeline doesn't
accept are dropped with a warning.
"""

from __future__ import annotations

import argparse
import inspect
import json
import time
from pathlib import Path

from persian_fusion import manifest

# Verify against the model cards before trusting a benchmark.
# ``_sizes`` (optional) is the card's native resolution table: each prompt's
# aspect ratio is snapped to the nearest entry. Without it the prompt's own
# width/height are used.
_QWEN_IMAGE_SIZES = [(1328, 1328), (1664, 928), (928, 1664), (1472, 1104), (1104, 1472), (1584, 1056), (1056, 1584)]
_QWEN_IMAGE_NEG = "低分辨率，低画质，肢体畸形，手指畸形，画面过饱和，蜡像感，人脸无细节，过度光滑，画面具有AI感。构图混乱。文字模糊，扭曲。"
PRESETS: dict[str, dict] = {
    # huggingface.co/Qwen/Qwen-Image-2512 (README "Quick Start"): 50 steps, true_cfg_scale 4.0,
    # the Chinese negative prompt below, aspect_ratios table.
    "Qwen/Qwen-Image-2512": {"num_inference_steps": 50, "true_cfg_scale": 4.0,
                             "negative_prompt": _QWEN_IMAGE_NEG, "_sizes": _QWEN_IMAGE_SIZES},
    "Qwen/Qwen-Image": {"num_inference_steps": 50, "true_cfg_scale": 4.0, "negative_prompt": " ",
                        "_sizes": _QWEN_IMAGE_SIZES},
    # huggingface.co/Qwen/Qwen-Image-2.1 (README): 40 steps, no CFG / negative prompt in the
    # examples, "Supported Aspect Ratios" table (2048-based).
    "Qwen/Qwen-Image-2.1": {"num_inference_steps": 40, "_sizes": [
        (2048, 2048), (2400, 1792), (1792, 2400), (2528, 1696), (1696, 2528), (2752, 1536), (1536, 2752)]},
    # huggingface.co/black-forest-labs/FLUX.2-klein-base-4B (README): 50 steps, guidance 4.0, 1024x1024.
    "black-forest-labs/FLUX.2-klein-base-4B": {"num_inference_steps": 50, "guidance_scale": 4.0},
    "black-forest-labs/FLUX.2-klein-4B": {"num_inference_steps": 4, "guidance_scale": 1.0},
}


def _snap(w: int, h: int, sizes: list[tuple[int, int]] | None) -> tuple[int, int]:
    """Nearest native size by log aspect ratio (or the requested size if no table)."""
    if not sizes:
        return w, h
    import math
    return min(sizes, key=lambda s: abs(math.log(s[0] / s[1]) - math.log(w / h)))


def _parse_sets(items: list[str]) -> dict:
    out = {}
    for it in items:
        k, v = it.split("=", 1)
        try:
            out[k] = json.loads(v)  # numbers, true/false, quoted strings
        except json.JSONDecodeError:
            out[k] = v
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF repo id or local path")
    ap.add_argument("--prompts", required=True, help="jsonl with id, prompt, text, family, width, height")
    ap.add_argument("--ids", nargs="*", default=None, help="only these prompt ids")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", dest="sets", action="append", default=[], help="pipeline kwarg override key=value")
    ap.add_argument("--lora", default=None, help="LoRA weights to load (pipe.load_lora_weights)")
    ap.add_argument("--lora-scale", type=float, default=1.0, help="LoRA strength (pipe.set_adapters weight)")
    ap.add_argument("--base-lora", default=None, help="a second LoRA applied at strength 1 under --lora (checkpoint B on A)")
    ap.add_argument("--fuse-lora", action="store_true",
                    help="merge the LoRA into the weights after loading (faster sampling; ~12.8 -> ~8 s/img at 1024)")
    ap.add_argument("--offload", action="store_true", help="enable_model_cpu_offload (low VRAM)")
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()

    import torch
    from diffusers import DiffusionPipeline

    t0 = time.perf_counter()
    pipe = DiffusionPipeline.from_pretrained(args.model, torch_dtype=getattr(torch, args.dtype))
    if args.base_lora:
        pipe.load_lora_weights(args.base_lora, adapter_name="base")
    if args.lora:
        pipe.load_lora_weights(args.lora, adapter_name="lora")
        if args.base_lora:
            pipe.set_adapters(["base", "lora"], adapter_weights=[1.0, args.lora_scale])
        elif args.lora_scale != 1.0:
            pipe.set_adapters(["lora"], adapter_weights=[args.lora_scale])
        if args.fuse_lora:
            pipe.fuse_lora()  # the adapter weight set above is applied; no second scaling
            pipe.unload_lora_weights()  # fused weights stay; the adapter layers are removed
    pipe.enable_model_cpu_offload() if args.offload else pipe.to("cuda")
    load_s = time.perf_counter() - t0
    accepted = set(inspect.signature(pipe.__call__).parameters)
    params = {**PRESETS.get(args.model, {}), **_parse_sets(args.sets)}
    sizes = params.pop("_sizes", None)
    dropped = {k for k in params if k not in accepted}
    if dropped:
        print(f"warn: {type(pipe).__name__} doesn't accept {sorted(dropped)}; dropping")
    params = {k: v for k, v in params.items() if k in accepted}
    print(f"{type(pipe).__name__} loaded in {load_s:.0f}s; params {params}")

    out = Path(args.out)
    (out / "img").mkdir(parents=True, exist_ok=True)
    rows, times = [], []
    # Resume: keep rows already written by an earlier (time-limited) run of the same output dir, skip those images.
    done = set()
    if (out / "manifest.jsonl").exists():
        for r in manifest.read(out / "manifest.jsonl"):
            if (out / r["image"]).exists():
                rows.append(r); done.add((r["prompt_id"], r["seed"]))
        if done:
            print(f"resuming: {len(done)} images already in {out}")
    for p in manifest.read(args.prompts):
        if args.ids and p["id"] not in args.ids:
            continue
        for seed in args.seeds:
            if (p["id"], seed) in done:
                continue
            w, h = _snap(p.get("width", 1024), p.get("height", 1024), sizes)
            t = time.perf_counter()
            image = pipe(
                prompt=p["prompt"], width=w, height=h,
                generator=torch.Generator("cuda").manual_seed(seed), **params,
            ).images[0]
            times.append(time.perf_counter() - t)
            rel = f"img/{p['id']}_s{seed}.png"
            image.save(out / rel)
            rows.append({
                "id": f"{p['id']}_s{seed}", "prompt_id": p["id"], "style": p.get("family", "-"),
                "text": p["text"], "prompt": p["prompt"], "image": rel, "seed": seed, "width": w, "height": h,
                "model": args.model, "lora": args.lora, "lora_scale": args.lora_scale if args.lora else None,
                "params": params, "seconds": round(times[-1], 1),
            })
            print(f"{rel}  {times[-1]:.1f}s")
            manifest.write(out / "manifest.jsonl", rows)  # after every image: a timed-out job keeps its rows
    manifest.write(out / "manifest.jsonl", rows)
    peak = torch.cuda.max_memory_allocated() / 2**30
    print(f"TIMING load_s={load_s:.0f} images={len(times)} "
          f"mean_s={sum(times) / max(1, len(times)):.1f} peak_gpu_gb={peak:.1f}")


if __name__ == "__main__":
    main()
