"""Local web UI (Gradio): type Persian text, choose the checkpoint, strength and number of seeds, get a ranked
gallery.  Start with ``persian-fusion app`` (needs ``pip install 'persian-fusion[app]'`` and a GPU).

One checkpoint is kept in GPU memory at a time; switching A <-> B reloads (about a minute).
"""

from __future__ import annotations

from persian_fusion.prompts import INKS, PAPERS_A, PAPERS_B, SCENES, SCRIPTS_B, TYPEFACES

_LOADED: dict = {}


def _model(checkpoint: str, weights: str | None):
    from persian_fusion.pipeline import PersianFusion
    if _LOADED.get("name") != checkpoint:
        _LOADED.clear()
        import gc
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
        _LOADED["name"], _LOADED["pf"] = checkpoint, PersianFusion(checkpoint, weights=weights)
    return _LOADED["pf"]


def build(weights: str | None = None):
    import gradio as gr

    def run(checkpoint, texts, seeds, first_seed, strength, steps, rank, paper_a, kind, typeface, ink, scene,
            paper_b, script, progress=gr.Progress()):
        lines = [t.strip() for t in (texts or "").splitlines() if t.strip()]
        if not lines:
            raise gr.Error("Type at least one Persian text (one per line; use | to split a verse for B).")
        ck = checkpoint[0]
        pf = _model(ck, weights)
        opts = ({"paper": paper_b, "script": script} if ck == "B" else
                {"kind": kind, "typeface": typeface, "ink": ink, "paper": paper_a,
                 "scene": None if scene == "(no scene: plain paper)" else scene})
        gallery, total, done = [], len(lines) * int(seeds), 0
        for text in lines:
            res = pf.generate(text, seeds=int(seeds), seed=int(first_seed), strength=float(strength),
                              steps=int(steps), rank=rank,
                              progress=lambda k, n: progress((done + k) / total, desc=f"{text[:30]} {k}/{n}"),
                              **opts)
            done += len(res)
            for r in res:
                cap = f"{r.text.replace(chr(10), ' / ')} · seed {r.seed}"
                if r.score is not None:
                    cap += f" · reader error {r.score:.2f}"
                gallery.append((r.image, cap))
        return gallery

    with gr.Blocks(title="Persian Fusion") as demo:
        gr.Markdown("# Persian Fusion\nPersian text and calligraphy with Qwen-Image-2.1 LoRAs. "
                    "**A**: everyday Persian on paper and in scenes. **B**: manuscript calligraphy of Persian poetry. "
                    "Not every attempt is right: generate several seeds and pick. The reader ranks by readability "
                    "(lower error = more readable), not beauty.")
        with gr.Row():
            with gr.Column(scale=1):
                checkpoint = gr.Radio(["A · everyday Persian", "B · calligraphy"], value="A · everyday Persian",
                                      label="Checkpoint")
                texts = gr.Textbox(label="Text (one per line; B: 'half 1 | half 2' for a verse)", lines=4,
                                   rtl=True, placeholder="نان تازه")
                seeds = gr.Slider(1, 16, value=6, step=1, label="Attempts (seeds) per text")
                first_seed = gr.Number(value=0, precision=0, label="First seed")
                strength = gr.Slider(0.0, 1.5, value=1.0, step=0.05,
                                     label="LoRA strength (best: A 1.0, B 0.5; B above 0.75 gets prettier but less correct)")
                steps = gr.Slider(10, 60, value=40, step=1, label="Sampling steps")
                rank = gr.Checkbox(value=True, label="Rank by the reader (most readable first)")
                with gr.Accordion("A: style", open=True) as acc_a:
                    kind = gr.Dropdown(["auto", "word", "phrase", "line"], value="auto", label="Kind")
                    typeface = gr.Dropdown(list(TYPEFACES), value="modern", label="Typeface")
                    ink = gr.Dropdown(INKS, value="black", label="Ink")
                    paper_a = gr.Dropdown(PAPERS_A, value="white paper", label="Paper")
                    scene = gr.Dropdown(["(no scene: plain paper)"] + list(SCENES), value="(no scene: plain paper)",
                                        label="Scene")
                with gr.Accordion("B: style", open=False) as acc_b:
                    paper_b = gr.Dropdown(PAPERS_B, value="aged cream", label="Paper")
                    script = gr.Dropdown(list(SCRIPTS_B), value="calligraphy", label="Hand (Shekasteh is weak)")
                go = gr.Button("Generate", variant="primary")
            with gr.Column(scale=2):
                out = gr.Gallery(label="Results (most readable first)", columns=2, height="auto")

        def on_ck(c):
            b = c.startswith("B")
            return gr.update(value=0.5 if b else 1.0), gr.update(open=not b), gr.update(open=b)

        checkpoint.change(on_ck, checkpoint, [strength, acc_a, acc_b])
        go.click(run, [checkpoint, texts, seeds, first_seed, strength, steps, rank, paper_a, kind, typeface, ink,
                       scene, paper_b, script], out)
    return demo


def launch(host: str = "127.0.0.1", port: int = 7860, weights: str | None = None, share: bool = False) -> None:
    build(weights).queue(max_size=8).launch(server_name=host, server_port=port, share=share)
