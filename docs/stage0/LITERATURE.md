# Text rendering in image generators: what works, and what it means for us (2026-12-02)

Survey by a research subagent (web sources). Markers: [V] verified from the source page, [M] from memory, not re-checked,
[I] inference for our setup. Treat [M]/[I] items as hypotheses.

**Headline:** no Persian text-to-image rendering work exists that we could find; Arabic script is a known failure case.
Arabic is missing from Glyph-ByT5-v2's 10 languages and from EasyText's; the Qwen-Image reports cover only English and
Chinese [V]. On the STIPLAR Arabic benchmark, AnyText2 scores 0.10, FLUX-Text 2.65, TextFlux 6.42, GlyphAtlas 39.55
(glyph-image-only 19.27), STELLAR per-language 55.86 [V, GlyphAtlas arXiv 2611.20192]. SD1.5 on Arabic words: CER 0.954,
0 % exact, insertions dominate (1.83 per letter), medial forms worst [V, SadafZehra error-analysis repo]. So stage 0 is
teaching a script from scratch.

| idea | used by | evidence | us |
|---|---|---|---|
| Synthetic rendered text, curriculum characters -> words -> sentences -> paragraphs; drop renders that fail; filter tiny/dense text | Qwen-Image [V] (arXiv 2508.02324), Glyph-ByT5-v2 [V] (frequent-word vocab per language), EasyText [V] (~1M synthetic + 20K HQ) | Qwen-Image ChineseWord Level-1 97.3 vs Level-3 6.5; EasyText ~0.93-0.99 char precision over 10 scripts | **doing it** (stage 0); add per-letter/contextual-form coverage, 2-3-letter joins, frequency-weighted words |
| Large text / resolution | Qwen-Image small-character filter [V]; GlyphAtlas small-text accuracy 17-27 % [V] | with a 16x VAE one latent cell = 16x16 px | **doing it** (word height 20-35 % of canvas); lines still small, watch them |
| Training budget | EasyText: LoRA on frozen FLUX, rank 128 -> 32, 48k steps x batch 24 at 512 + 12k at 1024 [V] | ~20-30x our pilots | **must scale**: 2000 steps is a smoke test, not a verdict; rank 64-128 worth testing |
| OCR-reward RL (GRPO / DPO) | Flow-GRPO [V] (arXiv 2505.05470): SD3.5-M text acc 59 % -> 92 %; TextAlign [V] | strongest proven lever, needs a model that is sometimes right first | **later** (after stage 0 reaches ~30-50 % word exact); offline OCR-ranked DPO is the cheap form |
| Text-region loss weighting / OCR perceptual loss | TextDiffuser [M], AnyText [V exists], RepText [V] | | **planned** (masks already written); perceptual OCR loss costly, later |
| Glyph-image / position conditioning (ControlNet, latent concat) | GlyphAtlas, EasyText, RepText, WeEdit [V] | biggest accuracy lever in the literature (GlyphAtlas doubles Arabic) | not now (changes the product: needs a renderer at inference); fallback path = "render glyphs, then restyle" with Qwen-Image's edit mode; glyph-latent init at inference (RepText) is training-free |
| Character/byte-level text encoder | Liu et al. ACL 2023 [V]: +15 pts frequent / +30 pts rare words vs T5 | | not feasible (would replace Qwen3-VL); cheap proxy to A/B: spell the text out letter by letter in the caption |
| Inference: AMO sampler, best-of-N with OCR rerank, CFG tuning | AMO [V] (arXiv 2411.19415): +32 % SD3, +36 % Flux | training-free | **later** (stage 4 / best-of-N already on the roadmap) |
| Mining real text images with OCR filtering | MARIO-10M, AnyWord-3M [V exists] | | after stage 0 (Persian OCR quality is the bottleneck) |

Other Persian corpora that exist (not checked further): PTDR-Synth (~200K words), Persian Pixel (343K pairs, arXiv
2607.20385, HF Omarrran/Persian_Pixel), MuSTEL (4.8M Persian lines). Check terms before use.

**Recommendations taken into the plan:** (1) curriculum with letter/contextual-form coverage, few large items per image;
(2) budget realism: judge stage 0 only after >= 10-20k effective steps; test
rank 64; (3) text-mask loss weighting + consistent quoted template + an A/B of a spelled-out caption; (4) validate the
OCR readers on clean Persian renders first (gate G0) and report CER, exact match, insertion rate and errors by letter
position; (5) after stage 0, OCR-ranked DPO / small Flow-GRPO, AMO / best-of-N; glyph-conditioned editing as a fallback.
