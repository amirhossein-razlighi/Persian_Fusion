---
name: persian-fusion
description: Generate and review Persian lettering in images, from shop signs to manuscript-style poetry, using the Persian Fusion CLI.
---

# Persian Fusion

Use the repository root as the working directory. Follow the [README](../../README.md) for cloning and hardware requirements. The model weights are for non-commercial use only. Built with Qwen.

1. Check the requested spelling, including punctuation and half-spaces. Preserve the supplied text. For a couplet use a single quoted argument with a vertical bar between halves.
2. Run `uv run --locked persian-fusion generate --help` to check CLI options without downloading models. Full inference needs an NVIDIA GPU. The first generation downloads large model files.
3. Choose A for ordinary text or scenes and B for manuscript poetry. Use a fresh output directory. With a smaller GPU try `--offload`. Keep arguments separate when invoking from code.
4. Read `results.json` in the output folder or each batch subfolder. Open the PNGs listed in `file`. Lower `reader_cer` is better. Review all candidates for scenes. A score of zero can hide spelling errors.
5. Return the selected image paths, requested text and seeds. Flag uncertain dots, joins or missing letters. Label the work as generated. If you could only check prompts, report that generation was not run.

```bash
uv run --locked --extra infer persian-fusion generate -c A "چای داغ" --scene shop_sign --seeds 6 --out outputs/shop
uv run --locked --extra infer persian-fusion generate -c B "چو ماه نو ره نظارگان بیچاره | زند به گوشهٔ ابرو و در نقاب رود" --seeds 12 --out outputs/verse
```

Use the default strength (A 1.0, B 0.5) and 40 steps first. For batches, replace the text argument with `--file lines.txt` containing one UTF-8 entry per line. For local adapters and readers, use `--weights ./weights`.
