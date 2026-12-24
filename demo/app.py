"""Demo page with three tabs: try a leaf photo, see each step inside the models, see all results.

    .venv\\Scripts\\python.exe demo\\app.py          (or double-click run_demo.bat)

Runs only on this computer (http://127.0.0.1:7860) and works offline. Uses the trained
PlantVillage checkpoints in results/checkpoints/; falls back to the CPU without a GPU.
"""
import argparse
import json
import os
import random
import socket
import sys
import time
import webbrowser
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402
from pytorch_grad_cam.utils.image import show_cam_on_image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from gradcam import GRID, gradcam_map, load_run  # noqa: E402
from src.data.cifar import to_model_input  # noqa: E402

DATA = json.loads((ROOT / "demo/demo_data.json").read_text(encoding="utf-8"))


def short(name):
    """Shorter display names for two clumsy PlantVillage labels."""
    return name.replace("Cercospora leaf spot Gray leaf spot", "Gray leaf spot").replace("Tomato: Tomato", "Tomato:")


CLASSES = [short(c) for c in DATA["classes"]]
TEST_LEAVES = ROOT / "demo/test_leaves"
LEAF_NAMES = json.loads((TEST_LEAVES / "labels.json").read_text(encoding="utf-8"))  # file name -> correct answer
RUNS = {"DeiT-Tiny": "pv_baseline_ft", "VCA-DeiT-Tiny": "pv_vca_ft"}
UNSURE = 0.60  # below this top confidence the page says the model is unsure
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODELS = {}


def load_models():
    for name, run in RUNS.items():
        MODELS[name] = load_run(run, DEVICE)[0]
        assert MODELS[name].head.out_features == len(CLASSES)
    analyse(Image.new("RGB", (224, 224)))  # warm-up, so the first real click is fast


def prepare(img):
    """Any photo -> 224x224 RGB: fix phone rotation, centre-crop to a square, resize as in training."""
    img = ImageOps.exif_transpose(img).convert("RGB")
    side = min(img.size)
    return ImageOps.fit(img, (side, side)).resize((224, 224), Image.BICUBIC)


def summary(run):
    return json.loads((ROOT / "results/logs" / run / "summary.json").read_text(encoding="utf-8"))


def overlay(base, patch_map):
    """Draw a 14x14 map over the photo (red = highest)."""
    m = F.interpolate(patch_map[None, None].float(), size=(224, 224), mode="bilinear", align_corners=False)[0, 0]
    m = (m - m.min()) / (m.max() - m.min() + 1e-8)
    return show_cam_on_image(base, m.cpu().numpy(), use_rgb=True)


@torch.no_grad()
def token_maps(x):
    """Last VCA layer, Stage I: where the positive and the negative contrast tokens look (14x14 each)."""
    model, seen = MODELS["VCA-DeiT-Tiny"], []
    attn = model.blocks[-1].attn
    hook = attn.softmax.register_forward_hook(lambda mod, inp, out: seen.append(out.detach()))
    model(x)
    hook.remove()
    stage1, n = seen[0][0].mean(0), attn.vct_num  # first softmax = Stage I, averaged over heads: [2n, 197]
    return [part.mean(0)[1:].reshape(GRID, GRID) for part in (stage1[:n], stage1[n:])]


def draw_grid(rgb):
    """The photo with white lines between its 14 x 14 patches, enlarged so the lines stay thin."""
    big = np.asarray(Image.fromarray(rgb).resize((672, 672), Image.BICUBIC)).copy()
    big[::48], big[:, ::48] = 255, 255
    return big


def analyse(img):
    """Everything the page shows for one photo."""
    img = prepare(img)
    rgb = np.asarray(img)
    x = to_model_input(torch.from_numpy(rgb.copy()).permute(2, 0, 1)[None].to(DEVICE))
    base = rgb.astype(np.float32) / 255
    results = {}
    table = ("| Model | Answer | Confidence | Second guess | Parameters | Accuracy on 3,640 test photos |\n"
             "|---|---|---|---|---|---|")
    for name, model in MODELS.items():
        with torch.no_grad():
            probs = model(x).softmax(-1)[0].float().cpu().numpy()
        cam = gradcam_map(model, x, probs.argmax())
        results[name] = probs, show_cam_on_image(base, cam, use_rgb=True)
        first, second = np.argsort(probs)[::-1][:2]
        info = summary(RUNS[name])
        table += (f"\n| {name} | {CLASSES[first]} | {probs[first]:.0%} | {CLASSES[second]} ({probs[second]:.0%}) "
                  f"| {info['params_M']:.2f} M | {info['test_top1']:.2f}% |")
    pos, neg = token_maps(x)
    contrast = overlay(base, pos - neg)
    steps = [rgb, draw_grid(rgb), overlay(base, pos), overlay(base, neg), contrast]
    return results, contrast, table, steps


def verdict(results):
    tops = [(name, CLASSES[p.argmax()], p.max()) for name, (p, _) in results.items()]
    if tops[0][1] == tops[1][1]:
        text = f"### Both models say: {tops[0][1]}"
    else:
        text = "### The models disagree\n" + "\n".join(f"- **{n}:** {c}" for n, c, _ in tops)
    unsure = [n for n, _, p in tops if p < UNSURE]
    if unsure:
        text += f"\n\n{' and '.join(unsure)}: low confidence, so treat this answer as a guess."
    return text


def run(img, truth=None):
    if img is None:
        raise gr.Error("Please upload a leaf photo or pick an example first.")
    t = time.perf_counter()
    results, contrast, table, steps = analyse(img)
    text = verdict(results)
    if truth:
        text += f"\n\nCorrect answer: **{truth}**"
    text += f"\n\n<small>Analysed in {time.perf_counter() - t:.1f} s</small>"
    outs = [text]
    for probs, cam in results.values():
        outs += [{CLASSES[i]: float(p) for i, p in enumerate(probs)}, cam]
    return outs + [contrast, table] + steps


def run_example(evt: gr.SelectData):
    ex = DATA["examples"][evt.index]
    img = Image.open(ROOT / "demo/examples" / ex["file"]).convert("RGB")
    return [img] + run(img, short(ex["true"]))


def run_file(path):
    """Upload button: open the chosen file, show it and analyse it."""
    try:
        img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    except Exception:
        raise gr.Error("This file could not be opened. Please choose a JPG or PNG photo.")
    return [img] + run(img)


def run_random():
    name = random.choice(list(LEAF_NAMES))
    img = Image.open(TEST_LEAVES / name).convert("RGB")
    return [img] + run(img, LEAF_NAMES[name])


def cost_table(size):
    """Patch-to-patch comparisons per head and layer: N x N against 4 x 49 x N."""
    n = (int(size) // 16) ** 2
    full, vca = n * n, 4 * 49 * n
    ratio = "the same cost" if full == vca else f"VCA needs **{full / vca:.1f}x fewer**" if full > vca else \
        f"VCA needs **{vca / full:.1f}x more**"
    return (f"| Image | Patches (N) | Standard attention (N x N) | VCA (4 x 49 x N) | Result |\n|---|---|---|---|---|\n"
            f"| {int(size)} x {int(size)} | {n:,} | {full:,} | {vca:,} | {ratio} |")


def accuracy_table():
    def top1(*runs):
        return sum(summary(r)["test_top1"] for r in runs) / len(runs)

    rows = [("CIFAR-100, trained from zero (average of 2 runs)", top1("baseline_scratch", "baseline_scratch_s2"),
             top1("vca_scratch", "vca_scratch_s2")),
            ("CIFAR-100, starting from ImageNet weights", top1("baseline_ft"), top1("vca_ft")),
            ("PlantVillage, from ImageNet weights, split photo by photo", top1("pv_baseline_ft"), top1("pv_vca_ft")),
            ("PlantVillage, from ImageNet weights, split leaf by leaf (stricter)", top1("pv_leaf_baseline_ft"),
             top1("pv_leaf_vca_ft"))]
    lines = ["| Test accuracy | DeiT-Tiny | VCA-DeiT-Tiny | Difference |", "|---|---|---|---|"]
    lines += [f"| {n} | {a:.1f}% | {b:.1f}% | {b - a:+.1f} points |" for n, a, b in rows]
    return "\n".join(lines)


def picture(label, **kw):
    return gr.Image(label=label, interactive=False, buttons=["fullscreen"], **kw)


def tab_try():
    with gr.Row():
        with gr.Column(scale=1):
            image = gr.Image(type="pil", label="Leaf photo", sources=["upload"], height=300)
            upload = gr.UploadButton("Upload a leaf photo", file_types=["image"], variant="primary")
            shuffle = gr.Button("Random test leaf")
            gr.Markdown(f"<small>No photo? {len(LEAF_NAMES)} test leaves are in `demo/test_leaves` inside the project "
                        "folder. Each file name is the correct answer.</small>")
        with gr.Column(scale=1):
            gr.Markdown("**Or click an example** (test photos, not used in training)")
            gallery = gr.Gallery([str(ROOT / "demo/examples" / e["file"]) for e in DATA["examples"]],
                                 show_label=False, columns=4, height="auto", allow_preview=False,
                                 object_fit="cover", buttons=[], interactive=False)
    outputs = [gr.Markdown()]
    with gr.Row():
        for name in RUNS:
            with gr.Column(min_width=250):
                outputs.append(gr.Label(num_top_classes=5, label=f"{name}: top 5 answers"))
                outputs.append(picture(f"{name}: where it looked (Grad-CAM)", height=300))
        with gr.Column(min_width=250):
            gr.Markdown("**How to read the heatmaps**\n\nRed areas mattered most for the answer, blue areas "
                        "least. They show where a model looked, not why it decided.\n\nThe map below is "
                        "special to VCA. The *How it works* tab explains it.")
            outputs.append(picture("VCA: contrast map", height=300))
    outputs.append(gr.Markdown())
    gr.Markdown(f"**Limits:** the models know only {len(CLASSES)} classes and always pick one of them, even for "
                "a photo that is not a leaf. They were trained on lab photos with plain backgrounds, so results "
                "on field photos are less reliable. This is a student project, not farming advice.")
    return image, upload, shuffle, gallery, outputs


def tab_steps():
    """Returns the five images that run() fills in."""
    out = []
    gr.Markdown("The pictures below use the photo from the *Try a leaf* tab. Analyse one there first.\n\n"
                "## Both models start the same way")
    with gr.Row():
        with gr.Column():
            gr.Markdown("**1. The photo becomes numbers.** It is resized to 224 x 224 pixels, and each pixel "
                        "is 3 numbers: red, green and blue.")
            out.append(picture("Input photo", height=320))
        with gr.Column():
            gr.Markdown("**2. It is cut into 196 patches** (14 x 14). Each patch becomes a list of 192 numbers, "
                        "called a token. One extra *class token* will give the final answer.")
            out.append(picture("196 patches", height=320))
    gr.Markdown("## 3. The patches share information: the only part that differs\n"
                "| | DeiT-Tiny (standard attention) | VCA-DeiT-Tiny |\n|---|---|---|\n"
                "| Idea | Every patch compares itself with every other patch | Patches talk through 49 summary "
                "tokens, in a positive and a negative version |\n"
                "| Like | A class where everyone talks to everyone | A class that talks through a few "
                "representatives |\n"
                "| Cost | Grows with N x N | Grows with N |\n\n"
                "**VCA on your photo (last of its 12 layers).** It subtracts the negative view from the positive "
                "one. What both views share cancels out, and the difference stays.")
    with gr.Row():
        for label in ("Positive tokens look here", "Negative tokens look here", "Positive minus negative (contrast)"):
            out.append(picture(label, height=300))
    gr.Markdown("Each map is stretched to the full colour range on its own, so compare the patterns, not the exact "
                "colours between maps.\n\n## 4. The answer\nAfter 12 layers, the class token is turned into one "
                "score per disease. The highest score is the answer.\n\n## Why does VCA exist? Move the slider")
    size = gr.Slider(160, 1024, value=224, step=32, label="Image width and height (pixels)")
    cost = gr.Markdown(cost_table(224))
    size.change(cost_table, size, cost, show_progress="hidden")
    return out


def tab_results():
    fig = ROOT / "results/figures"
    gr.Markdown("**Question:** is Visual-Contrast Attention (VCA, NeurIPS 2025) better than standard attention in a "
                "small Vision Transformer? We trained both models the same way and changed only the attention.\n\n"
                + accuracy_table() +
                "\n\n- **From zero, VCA is clearly better.**\n- **With ImageNet weights, DeiT-Tiny is better.** The "
                "likely reason: those weights were learned with standard attention, and VCA's new parts start "
                "from random values.\n- **Why two PlantVillage rows?** The dataset has about 4 photos of each leaf. In the first "
                "split, most test leaves also had photos in training, so the test was too easy. In the stricter split, "
                "all photos of a leaf stay on one side.")
    for title, text, name in [
        ("Learning curves", "Accuracy after each epoch (one pass over the training images). Left: starting from "
         "ImageNet weights. Right: from zero (first of the 2 runs).", "curves.png"),
        ("Speed and memory", "When predicting on large images (384 px and up), VCA is faster and lighter than standard "
         "attention, but a training step takes longer. PyTorch's optimised "
         "version of standard attention (dashed) is still the fastest.", "benchmark_resolution.png"),
        ("How many summary tokens?", "49, the paper's default, works best.", "ablation_tokens.png"),
        ("Which diseases get mixed up?", "Rows are the true disease, columns the model's answer. VCA's main mistake: "
         "gray leaf spot called Northern Leaf Blight. (Photo by photo split, the same models as in the demo.)", "confusion_plantvillage.png"),
    ]:
        gr.Markdown(f"## {title}\n{text}")
        gr.Image(str(fig / name), show_label=False, interactive=False, buttons=["fullscreen"],
                 height=380 if name.startswith("ablation") else None)


def build():
    with gr.Blocks(title="Leaf disease demo: DeiT-Tiny vs VCA", analytics_enabled=False) as page:
        gr.Markdown("# Leaf disease demo: DeiT-Tiny vs VCA\n"
                    "Upload a photo of one **tomato, potato or corn** leaf. Two Vision Transformers name the "
                    "disease and show where they looked: one with standard attention (DeiT-Tiny), one with "
                    "Visual-Contrast Attention (VCA).")
        with gr.Tab("1. Try a leaf"):
            image, upload, shuffle, gallery, outputs = tab_try()
        with gr.Tab("2. How it works", render_children=True):
            outputs += tab_steps()
        with gr.Tab("3. Our results"):
            tab_results()
        upload.upload(run_file, upload, [image] + outputs)
        shuffle.click(run_random, None, [image] + outputs)
        image.upload(run, image, outputs)  # drag and drop, or a click on the photo area
        image.clear(lambda: [None] * len(outputs), None, outputs)
        gallery.select(run_example, None, [image] + outputs)
    return page


def already_running(port):
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", port)) == 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--open", action="store_true", help="open the page in the default browser")
    args = ap.parse_args()
    if already_running(args.port):
        print(f"The demo is already running at http://127.0.0.1:{args.port}\n"
              "To restart it, close the other demo window first, then start it again.")
        if args.open:
            webbrowser.open(f"http://127.0.0.1:{args.port}")
        sys.exit()
    missing = [r for r in RUNS.values() if not (ROOT / "results/checkpoints" / r / "best.pt").exists()]
    if missing:
        sys.exit(f"Trained models not found: {', '.join(missing)}.\nCopy these folders into results/checkpoints "
                 "from the laptop that trained them, or train them with scripts/train.py (see README.md).")
    print(f"Loading both models on {DEVICE} ...")
    load_models()
    theme = gr.themes.Default(primary_hue="blue", font=["Segoe UI", "sans-serif"], font_mono=["Consolas", "monospace"])
    build().launch(server_name="127.0.0.1", server_port=args.port, share=False, inbrowser=args.open, theme=theme)
