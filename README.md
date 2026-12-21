# Persian Fusion · پرشین فیوژن

Put **چای داغ** on a shop sign or write a verse of Hafez on manuscript paper. Give Persian Fusion the Persian text you want to see. It builds the prompt, generates several images and ranks them by how closely a text reader can match your words.

[Model weights](https://huggingface.co/AmirHossein-razlighi/persian-fusion) · [Dataset](https://huggingface.co/datasets/AmirHossein-razlighi/persian-fusion-data) · [How I built it](https://amirhossein-razlighi.github.io/blog/persian-fusion/) · [Agent guide](skills/persian-fusion/SKILL.md)

**Built with Qwen.** The model weights are for non-commercial use only.

| A · Everyday Persian | B · Poetry and calligraphy |
|---|---|
| ![Generated Persian writing on paper and in scenes](docs/assets/showcase_A.jpg) | ![Generated Persian poetry in a manuscript style](docs/assets/showcase_B.jpg) |
| Words, short phrases, signs and book covers | One half-line or a couplet on manuscript paper |
| Start with 6 attempts | Start with 8 attempts, or 12 for a couplet |

These examples were selected from 6–12 attempts each. Check the lettering yourself, especially the dots and joins. The reader can miss mistakes.

## Generate your first image

You’ll need [uv](https://docs.astral.sh/uv/), Git and an NVIDIA GPU. Plan for roughly 40 GB of GPU memory in bfloat16. For a smaller GPU, try adding `--offload` to the **generate** command. It uses system RAM and runs more slowly.

Run these commands in a terminal. The checkout requests Python 3.12 and uv can install it for you.

```bash
git clone https://github.com/amirhossein-razlighi/Persian_Fusion.git
cd Persian_Fusion
uv run --locked --extra infer persian-fusion generate -c A "چای داغ" --scene shop_sign --seeds 6 --out outputs/tea
```

The first run downloads [Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1), the required adapters and a reader from Hugging Face. The model files are large. No login, training dataset or separate font download is needed for generation.

Open **`outputs/tea/`**. Start with the PNG whose name begins with `rank01_`, then compare the others. In scenes the reader sees the whole image and can rank a good sign poorly. Use a new output directory for each run to avoid mixing or overwriting results.

## Prefer a local web app?

From the repository root, run:

```bash
uv run --locked --extra app persian-fusion app
```

Open [127.0.0.1:7860](http://127.0.0.1:7860), choose A or B, enter one text per line and click **Generate**. For a couplet, put both halves on one line separated by `|`. The app loads one checkpoint at a time. Switching checkpoints can take a while.

## More examples

Pass the exact Persian text in quotes. The tool supplies the scene description and letter shapes.

```bash
# A birthday greeting on plain paper
uv run --locked --extra infer persian-fusion generate -c A "تولدت مبارک" --out outputs/greeting

# A half-line of poetry on blue paper
uv run --locked --extra infer persian-fusion generate -c B "بیا که ما سپر انداختیم اگر جنگ است" --paper blue --seeds 8 --out outputs/blue

# A couplet. Keep the vertical bar inside the quotes.
uv run --locked --extra infer persian-fusion generate -c B "چو ماه نو ره نظارگان بیچاره | زند به گوشهٔ ابرو و در نقاب رود" --seeds 12 --out outputs/hafez

# List available scenes, typefaces, inks and paper colours
uv run --locked --extra infer persian-fusion generate --help
```

| To do this | Use |
|---|---|
| Process a batch | Replace the quoted text with `--file poems.txt`. Use UTF-8, one entry per line. Multiple inputs get separate subfolders. |
| Repeat a seed | `--seed 42 --seeds 1` starts with seed 42 and makes one attempt. |
| Skip ranking | `--no-rank` saves files by seed and leaves the reader score empty. |
| Use local adapters and readers | `--weights ./weights` expects the model repository’s `checkpoint_A/`, `checkpoint_B/` and `readers/` layout. Qwen still loads separately. |

Each output folder includes `results.json` with filenames, seeds, text, prompts, generation settings and reader scores. Lower `reader_cer` is better. Zero means the reader returned the requested text. It can still overlook a misspelling.

### Python

Save this as `example.py` and run `uv run --locked --extra infer python example.py`.

```python
from persian_fusion.pipeline import PersianFusion

model = PersianFusion("B")
images = model.generate("تا چه کرد آن که نقش روی تو بست", seeds=8, paper="aged cream")
images[0].image.save("best.png")
print(images[0].seed, images[0].score)
```

## Choosing settings

- **A** defaults to 1024 × 1024. The released adapter already incorporates the training-time scale of 0.7. Leave its strength at 1.0.
- **B** loads A underneath and defaults to strength 0.5. At 0.75 the writing can be more ornate and less accurate. Half-lines use 1600 × 640 and couplets use 1344 × 768.
- Both use 40 steps. Start with the defaults and vary the seed before changing strength.
- Use Persian script. Latin letters, Western digits, very small text, long passages and styles such as Shekasteh are unreliable.

## Development

You can check the CLI and build prompts without a GPU or a model download.

```bash
uv run --locked persian-fusion --help
uv run --locked python -c "from persian_fusion.prompts import prompt_a; print(prompt_a('چای داغ', scene='shop_sign').prompt)"
```

Run the test suite with `uv run --locked --extra infer pytest -q`. For font coverage tests, run `uv run --locked python scripts/fetch_fonts.py` first.

| Start here | What you’ll find |
|---|---|
| [Pipeline](src/persian_fusion/pipeline.py) | Model loading, adapters, seeds and ranking |
| [Prompts](src/persian_fusion/prompts.py) | Letter shaping, scene templates and verse layout |
| [Reader](src/persian_fusion/reader.py) | Recognition and scoring |
| [Research scripts](scripts/README.md) | Data preparation, training and evaluation |
| [Evaluation notes](docs/stage0/results.md) | Early experiments and scores by text length |

## Licences and credits

- [Code](LICENSE) is released under CC0 1.0. Fonts retain their own licences.
- [Weights](MODEL_LICENSE.md) are distributed under the Qwen Research License for non-commercial use. See [NOTICE](NOTICE).
- The [dataset](https://huggingface.co/datasets/AmirHossein-razlighi/persian-fusion-data) requires accepting its access terms on Hugging Face. It is CC BY-NC-SA 4.0 overall, with source-specific terms and credits per row.

Thanks to [Ganjoor](https://ganjoor.net) for the poems and manuscript references and to the Qwen team for the base model. Please identify generated calligraphy as generated when sharing it.
