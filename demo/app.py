"""Real or Rendered? demo: is this image a photo or AI-generated?

    python demo/app.py            open http://localhost:7860
    python demo/app.py --share    also print a public link (use on Colab as the backup)

Shows Frozen CLIP (our reproduction of the published UnivFD detector) next to the final model, both scoring the
image exactly as in our tests and judged at their own validation cutoffs. "Simulate sharing" applies the test's
sharing damage (half size, then JPEG 75) and scores the result again. For the final model the page also shows
the 128 px crop its noise branch reads, the high-frequency residual its fixed filters see, how much it trusts
the noise branch for this image (the gate), and the three compression cues the gate reads.
"""
import argparse
import html

import gradio as gr
import numpy as np
from PIL import Image

from common import images, load_detectors, models
from ror import degrade
from ror.predict import CUES

AI_COLOR, REAL_COLOR = "#eb6834", "#2a78d6"
CSS = """
.card {border: 1px solid #e1e0d9; border-radius: 10px; padding: 14px 16px; margin-bottom: 10px; background: #fcfcfb;}
.card, .card * {color: #0b0b0b;}
.card h3 {margin: 0 0 4px 0; font-size: 1.05rem; color: #0b0b0b;}
.card .verdict {font-size: 1.6rem; font-weight: 700; margin: 4px 0;}
.card .muted {color: #52514e; font-size: 0.85rem;}
.bar {position: relative; height: 16px; background: #eeede8; border-radius: 8px; margin: 8px 0 4px 0;}
.bar .fill {position: absolute; left: 0; top: 0; bottom: 0; border-radius: 8px;}
.bar .cut {position: absolute; top: -4px; bottom: -4px; width: 2px; background: #0b0b0b;}
.inside td {padding: 2px 10px 2px 0; color: #0b0b0b;}
table.compare {border-collapse: collapse; width: 100%;}
table.compare td, table.compare th {padding: 6px 8px; border-bottom: 1px solid #e1e0d9; text-align: left;}
.card table, .card tr, .card td, .card th {border: none !important; background: transparent;}
.card tr {border-bottom: 1px solid #e1e0d9 !important;}
"""
# Always the light theme, so the recorded and the live demo look the same on any machine.
LIGHT = ("<script>if (!location.search.includes('__theme')) {const u = new URL(location); "
         "u.searchParams.set('__theme', 'light'); location.replace(u);}</script>")

DETECTORS = {}
NAMES = {}


def card(label, r):
    color = AI_COLOR if r.ai else REAL_COLOR
    return f"""<div class="card"><h3>{html.escape(label)}</h3>
<div class="verdict" style="color:{color}">{r.verdict}</div>
<div class="muted">P(AI) = <b>{r.p:.3f}</b> &middot; {r.confidence} &middot; cutoff {r.cutoff:.3f} (chosen on validation)</div>
<div class="bar"><div class="fill" style="width:{r.p * 100:.1f}%; background:{color}"></div>
<div class="cut" style="left:{r.cutoff * 100:.1f}%"></div></div>
<div class="muted">0 = certainly a photo &nbsp;&nbsp; 1 = certainly AI &nbsp;&nbsp; black line = cutoff</div></div>"""


def inside(r):
    if r.gate is None:
        return ""
    cues = "".join(f"<tr><td>{name}</td><td><b>{v:+.1f}</b> SD</td></tr>" for name, v in zip(CUES, r.cues or []))
    return f"""<div class="card"><h3>Inside the final model</h3>
<table class="inside"><tr><td>Gate: trust in the noise branch</td><td><b>{r.gate:.2f}</b> (0 = ignored, 1 = full)</td></tr></table>
<div class="muted" style="margin-top:8px">Compression cues the gate reads (0 = like a typical training image):</div>
<table class="inside">{cues}</table></div>"""


def enlarge(array, size=256):
    return Image.fromarray(array).resize((size, size), Image.NEAREST)


def score(img):
    """Score an image with every model; returns the page's outputs."""
    if img is None:
        return "", "", "", None, None
    results = {code: d(img) for code, d in DETECTORS.items()}
    (base_label, base), (final_label, final) = models()
    r = results[final]
    crop = enlarge(r.crop) if r.crop is not None else None
    residual = enlarge(r.residual) if r.residual is not None else None
    return card(base_label, results[base]), card(final_label, r), inside(r), crop, residual


def share(img):
    """The test's sharing damage, and a before/after table for both models."""
    if img is None:
        return None, ""
    shared = degrade.shared(img.convert("RGB"))
    rows = ""
    for label, code in models():
        before, after = DETECTORS[code](img), DETECTORS[code](img, shared=True)
        rows += (f"<tr><td>{html.escape(label)}</td><td>{before.p:.3f} &rarr; {before.verdict}</td>"
                 f"<td>{after.p:.3f} &rarr; <b style='color:{AI_COLOR if after.ai else REAL_COLOR}'>{after.verdict}</b></td>"
                 f"<td>{after.p - before.p:+.3f}</td></tr>")
    w, h = shared.size
    table = f"""<div class="card"><h3>After sharing</h3>
<div class="muted">Half size, then saved as JPEG at quality 75, as a messaging app does: now {w} &times; {h} px.</div>
<table class="compare"><tr><th>Model</th><th>As given</th><th>After sharing</th><th>Change in P(AI)</th></tr>{rows}</table></div>"""
    return shared, table


def build():
    with gr.Blocks(title="Real or Rendered?") as app:
        gr.Markdown("# Real or Rendered?\nIs this image a photo, or was it made by an AI image generator? "
                    "Two detectors judge it: the published approach (Frozen CLIP) and our final model.")
        with gr.Row():
            with gr.Column(scale=5):
                image = gr.Image(type="pil", label="Image", height=380, sources=["upload", "clipboard"])
                if images():
                    gr.Examples([str(p) for p in images()], inputs=image, label="Demo images", examples_per_page=12)
                share_button = gr.Button("Simulate sharing", variant="secondary")
            with gr.Column(scale=6):
                base_card, final_card = gr.HTML(), gr.HTML()
                with gr.Row():
                    crop = gr.Image(label="Crop the noise branch reads (128 px, original resolution)", height=200,
                                    interactive=False)
                    residual = gr.Image(label="High-frequency residual (fixed SRM filters)", height=200,
                                        interactive=False)
                inside_card = gr.HTML()
        with gr.Row():
            shared_image = gr.Image(label="The shared copy", height=260, interactive=False)
            shared_table = gr.HTML()
        image.change(score, image, [base_card, final_card, inside_card, crop, residual])
        image.change(lambda _: (None, ""), image, [shared_image, shared_table])
        share_button.click(share, image, [shared_image, shared_table])
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--share", action="store_true", help="also create a public link (for the Colab backup)")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    print("loading models (about 20 s)...")
    DETECTORS.update(load_detectors())
    build().launch(share=args.share, server_port=args.port, css=CSS, theme=gr.themes.Default(), head=LIGHT)


if __name__ == "__main__":
    main()
