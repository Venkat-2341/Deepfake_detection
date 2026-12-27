"""The website.  Run:  python -m app.main   then open http://127.0.0.1:7860"""
import html
import os
from pathlib import Path

from src.config import ROOT, load_config

os.environ.setdefault("GRADIO_TEMP_DIR", str(ROOT / "data" / "web_temp"))
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr  # noqa: E402  (the settings above must come first)

from app.detector import FAKE, NO_FACE, REAL, UNSURE, Detector  # noqa: E402
from app.feedback import save_feedback  # noqa: E402
from app.heatmap import overlay  # noqa: E402

SITE = load_config("website")
CARD_STYLE = {FAKE: "fake", REAL: "real", UNSURE: "unsure", NO_FACE: "none"}
BUSY_CARD = "<div class='verdict busy'><h2>Checking your photo…</h2></div>"
ALWAYS_LIGHT = "() => document.body.classList.remove('dark')"     # the design has one colour scheme


def percent(value):
    return "over 99%" if value > 0.99 else f"{value:.0%}"


def verdict_card(result):
    """Headline first, then the confidence, then any warnings."""
    lines = {FAKE: "confidence that this face is fake", REAL: "confidence that this face is real"}
    details = ""
    if result.verdict in lines:
        details = (f"<p class='number'><b>{percent(result.confidence)}</b> {lines[result.verdict]}</p>"
                   f"<div class='bar'><div style='width:{result.confidence:.0%}'></div></div>")
    elif result.verdict == UNSURE:
        details = f"<p class='number'><b>{result.fake_probability:.0%}</b> chance of fake: too close to call</p>"
    notes = "".join(f"<li>{html.escape(n)}</li>" for n in result.warnings)
    return (f"<div class='verdict {CARD_STYLE[result.verdict]}'><h2>{result.verdict}</h2>{details}"
            f"{f'<ul>{notes}</ul>' if notes else ''}</div>")


def build(detector):
    def screen(moved, card="", face=None, heat=None, result=None):
        """Values for every changing part of the page, in the order of `parts` below."""
        found = face is not None
        return [gr.update(elem_classes=["moved"] if moved else []), gr.update(visible=moved), card,
                gr.update(visible=found), face, heat, gr.update(visible=found), False, "", result,
                *[gr.update(interactive=True)] * 3]

    def check(photo):
        if photo is None:                       # photo removed: back to the start screen
            yield screen(moved=False)
            return
        yield screen(moved=True, card=BUSY_CARD)
        result = detector.analyse(photo)
        heat = None
        if result.face is not None:
            heat = overlay(result.face, detector.model.area_influence(result.face, SITE["heatmap_grid"]))
        yield screen(True, verdict_card(result), result.face, heat, result)

    def answer(choice, result, consent):
        if result is None:
            raise gr.Error("Please upload a photo first.")
        kept = save_feedback(result, choice, consent)
        message = "**Thank you!** " + ("Your answer and the cropped face were saved for review." if kept
                                       else "Your answer was saved. The photo was not.")
        return message, None, *[gr.update(interactive=False)] * 3

    with gr.Blocks(title="Deepfake face checker", analytics_enabled=False,
                   delete_cache=(60, SITE["delete_uploads_after"])) as site:
        state = gr.State()
        gr.HTML("<div class='hero'><h1>Real or deepfake?</h1><p>Upload a photo of a face and find out in seconds.</p></div>")
        with gr.Row(elem_id="stage"):
            with gr.Column(elem_id="photo-side") as photo_side:
                photo = gr.Image(type="pil", show_label=False, sources=["upload", "clipboard"], height=420,
                                 elem_id="photo", buttons=[])
                gr.Markdown(f"Temporary copies are deleted after about {SITE['delete_uploads_after'] // 60} minutes.",
                            elem_classes="small")
            with gr.Column(elem_id="result-side", visible=False) as result_side:
                card = gr.HTML()
                with gr.Column(visible=False, elem_id="pictures") as pictures:
                    with gr.Row():
                        face = gr.Image(label="Face checked", interactive=False, height=210, buttons=[])
                        heat = gr.Image(label="Influence (rough)", interactive=False, height=210, buttons=[])
                    gr.Markdown("Orange pushed the score towards **fake**, purple towards **real**. "
                                "A rough hint, not a map of edited areas.", elem_classes="hint")
                with gr.Column(visible=False, elem_id="feedback") as ask:
                    gr.Markdown("### Want to make this better? We'd love your feedback!\n"
                                "Is this photo actually real or fake?")
                    with gr.Row():
                        choices = [gr.Button(text, elem_classes=["choice", style]) for text, style in
                                   (("Real", "is-real"), ("Fake", "is-fake"), ("Don't know", "is-unknown"))]
                    consent = gr.Checkbox(label="I'm willing to let you keep this face and train the model with it", value=False)
                    gr.Markdown("Optional. Only tick this if you have the right to share the photo.", elem_classes="hint")
                    thanks = gr.Markdown()
        parts = [photo_side, result_side, card, pictures, face, heat, ask, consent, thanks, state, *choices]
        photo.change(check, photo, parts, api_name="check", show_progress="hidden", trigger_mode="always_last")
        for choice in choices:
            choice.click(answer, [choice, state, consent], [thanks, state, *choices], api_name=False)
        site.load(None, js=ALWAYS_LIGHT)
    return site


def main():
    font = ["system-ui", "sans-serif"]            # no fonts loaded from other servers
    theme = gr.themes.Default(primary_hue="blue", font=font, font_mono=["monospace"])
    # 127.0.0.1 = reachable from this machine only; no public link.
    build(Detector()).launch(server_name="127.0.0.1", server_port=int(os.environ.get("PORT", 7860)), share=False,
                             theme=theme, css=Path(__file__).with_name("style.css").read_text(),
                             max_file_size=SITE["max_upload"], footer_links=[])


if __name__ == "__main__":
    main()
