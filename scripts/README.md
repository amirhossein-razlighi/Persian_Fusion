# Research scripts

For generation with the published weights, follow the [quick start](../README.md#generate-your-first-image). These scripts are for experiments and dataset preparation. Run them from the repository root.

## Render sample text on a CPU

```bash
uv run --locked python scripts/fetch_fonts.py
uv run --locked python scripts/render_seed.py --out outputs/renders
```

Inspect the PNGs and `outputs/renders/manifest.jsonl`. This typesets the seed texts with fonts. It does not load the image model.

## Training and evaluation

Start with `uv run --extra cuda python scripts/train_lora_qwenimage21.py --help` on a compatible NVIDIA system. Research scripts may require additional libraries, model downloads, source manifests and separately prepared datasets. See each script’s docstring for inputs. Paths are relative to the working directory unless specified explicitly.

| Area | Scripts |
|---|---|
| Training | `train_lora_qwenimage21.py` (LoRA trainer: logit-normal timesteps, embed cache, `--base_lora`, source x sigma text weighting), `merge_embed_cache.py`, `train_lora_qwenimage21_i2i.py` |
| Checkpoint A data | `make_stage0.py` (vocab, renders, eval tiers, scene prompts), `make_ckA_mix.py` |
| Checkpoint B data | `make_synth.py` (synthetic calligraphy renders), `make_paper_bank.py`, `make_real_lines.py`, `make_B3_mixes.py` and the real-data tools |
| Generation / evaluation | `generate.py`, `score.py` (VLM readers), `pf_reader.py` (train / read the PF-readers), `stage0_report.py`, `make_showcase_prompts.py` |
| Probes and older experiments | `latent_font.py`, `vae_floor.py`, `loss_probe.py`, `script_cls.py`, `script_check.py`, `render_seed.py`, `eval_table.py`, `make_eval_prompts.py`, `make_eval_texts.py`, `mac/` |

## Dataset release

`build_hf_dataset.py` builds the [Hugging Face dataset](https://huggingface.co/datasets/AmirHossein-razlighi/persian-fusion-data) as Parquet subsets (one per source / licence, images
embedded) from locally prepared source files, using the per-manuscript licence audit; `make_dataset_card.py` writes its card
(counts, sizes, licences and the credit table) from the built files.

The raw source directories and manuscript licence audit are not bundled. To use the released data directly, request access on the dataset page. The dataset builder additionally requires the Hugging Face `datasets` library.
