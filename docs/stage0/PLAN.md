# Stage 0: teach the model to write plain Persian correctly

Calligraphy, Nastaliq, Ghajar, colours, drawings and every other style come
**only after** stage 0 passes its bar. Nothing in this plan trains on calligraphy.

## Why

Pilots v1 / v1.1 / v2 improved style but not spelling. By visual review most generated text is wrong: incorrect
characters, invented words, unreadable letters. The share of images the OCR readers recover almost exactly (CER < 0.10)
was 7/50 for the base model and 2/50 for v1. The OCR-CER "improvements" had never been checked against a human.

## Goal and bar

Given a prompt that quotes a Persian word or phrase, the model writes **exactly that text**, sharp and clean, and
nothing else (no invented words, no blur, no stray marks).

Held-out eval (words, phrases and lines never seen in training), three tiers:

| tier | content | bar to pass stage 0 |
|---|---|---|
| T1 | single letters, isolated words (2-6 letters) | exact match (CER = 0) on >= 80 % |
| T2 | 2-3 word phrases | CER < 0.10 on >= 70 %, exact on >= 40 % |
| T3 | one full line (5-8 words) | CER < 0.15 on >= 60 % |

and **invented-text rate** (the reading is > 1.5x the requested length, or contains words not in the request) < 5 %.
Plus a blind check by a reader (12 images, readable / partly / not): >= 9 of 12 readable.

## Metric validity (done before anything is trained)

The OCR pair is only trusted where it has been checked. On clean large text in a plain font the render floor must be
CER < 0.03 on the held-out tiers (OCR of a *perfect* font render of the same text). If the floor is higher, that tier's
metric is not used. The reader’s blind checks are the ground truth and are repeated at every gate; the correlation of
OCR CER with the reader’s marks is reported.

## Data

Exact-label sources only, so a label can never be wrong:

1. **Our font renderer** (HarfBuzz, exact by construction): words, phrases and lines in clean readable scripts (modern
   sans, Naskh; display) at large size, on plain and lightly textured backgrounds. Unlimited, with controlled difficulty.
2. **Garshasp-70C** (AliShafiee2003, CC-BY-4.0, synthetic): used for its **vocabulary and phrase list** (general Persian,
   not only poetry), and optionally for its font variety. Its 48 px strips are too small to train on directly.
3. **MR3z4 handwriting OCR** (CC-BY-NC-SA-4.0, real handwritten pages with word boxes): real handwriting words, later
   in the mix and as a robustness probe. Non-commercial use only.
4. Poetry stays for stage 1, not stage 0.

Curriculum inside stage 0 (each sample's caption states exactly the text): letters and isolated words -> two- and
three-word phrases -> full lines. Text is **large** (the Qwen VAE halves to 1/16, so small text is lost).

## Training

Same trainer as before (`scripts/train_lora_qwenimage21.py`, LoRA on Qwen-Image-2.1, 1024-class buckets), with two
additions that the failures point to: **text-region loss weighting** (the exact mask is known from the renderer) and a
**larger sample budget** than the 8k samples of pilots v1/v2.

## Gates (stop early, don't sink time into a wrong thing)

| gate | when | what | pass | if it fails |
|---|---|---|---|---|
| G0 data | before training | 24 random training images viewed by me; OCR round-trip on 200 training images | OCR CER on the training images < 0.03 on clean tiers; labels visibly match | fix the generator; no training |
| G1 smoke | step 300 | loss finite and falling; 24 held-out T1 words generated | not blank / not all-identical, exact-match >= base | fix before any long run |
| G2 pilot | step 2000 (~8k samples) | full held-out eval, all tiers, + sheet | T1 exact beats base by >= 15 points | diagnose (data? size? lr? mask weight?), change one thing, retry once |
| G3 human | step 2000 | 12 blind images to a reader | >= 6 of 12 readable | stop and rethink; do not continue |
| G4 scale | steps 5000, 10000, ... | same eval every 1000-2000 steps, trend table | gains continue; else stop | |
| G5 stage 0 done | bar above | full eval + visual check | all tiers meet the bar | |

Interim evals are small (T1 40 words, T2 30 phrases, T3 20 lines, one fixed prompt set, seed 0) so each takes ~15 min.

See [evaluation results](results.md) for scores by checkpoint.

## Experiments

Each arm changes **one thing** against the plain stage-0 baseline, same data, same steps, same held-out eval (seed 0),
and every finished arm is shown to a reader as images before any conclusion is drawn from metrics.

| id | idea | what changes | first test |
|---|---|---|---|
| E0 | VAE floor | none (encode/decode perfect renders, OCR + view) | sets the minimum usable text size; < 15 GPU-min |
| E1 | letter-shape captions | caption also carries the text in Arabic Presentation Forms (one token per letter-shape; checked: کتابخانه = 5 BPE tokens normally, 8 letter-shape tokens in presentation forms) | A/B arm of the first pilot |
| E2 | latent font | training-free: paste VAE-encoded glyph latents, partial-noise refine | baseline for "correct by construction" |
| E3 | image spell-checker | edit-mode LoRA on (corrupted render -> correct render) pairs; corruptions = dot moves, same-family swaps, doubled pieces, stray marks; generate -> fix loop | after the img2img trainer port |
| E4 | rasm then dots | dotless pass + dot-only inpainting on a zoomed crop | after E1/E3 results |
| E5 | dot-weighted loss | exact dot masks from dotless-letter renders (U+066E etc.), loss upweighted on dots | with text-region weighting |
| E6 | token-to-region attention | per-letter attention loss to the renderer's glyph boxes | later |
| E7 | write big, then shrink | text region generated at 2-3x and composited | inference-only, later |
| E8 | calligraphic dot-unit grid | proportion grid for the calligraphy stage | stage 1+ |

Order: E0 -> pilot (baseline vs E1) -> E2 -> E3 -> decide E4-E7 from the error types that remain.
