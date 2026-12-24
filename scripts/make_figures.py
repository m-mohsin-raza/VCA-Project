"""Results figures and tables for the report, built from the saved training logs.

Reads results/logs/<run>/{log.csv, summary.json, test_predictions.npz} and writes:
  results/figures/curves.png            validation top-1 and training loss per epoch (fine-tuned | from scratch)
  results/figures/test_accuracy.png     test top-1, DeiT-Tiny vs VCA, per setting
  results/figures/efficiency.png        time per epoch, peak GPU memory, parameters
  results/figures/per_class_cifar.png   CIFAR-100 classes where VCA gains / loses most (fine-tuned pair)
  results/figures/ablation_tokens.png   test top-1 vs number of contrast tokens (if ablation runs exist)
  results/figures/confusion_plantvillage.png  confusion matrices (if PlantVillage runs exist)
  results/results_table.md / .csv       every finished run in one table (for the report)

CPU only; safe to run while training. Runs that have not finished are skipped
(or drawn as "running" in the curves). From the project root:
    .venv\\Scripts\\python.exe scripts\\make_figures.py
"""
import csv
import json
import pickle
from pathlib import Path

import matplotlib
import matplotlib.ticker  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LOGS, FIGS = ROOT / "results/logs", ROOT / "results/figures"

# Colour = model identity, the same in every figure (validated default palette, slots 1 and 2).
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
MODEL = {"baseline": ("DeiT-Tiny", BLUE), "vca": ("VCA-DeiT-Tiny", ORANGE)}
SETTINGS = [("ft", "CIFAR-100\nfine-tuned"), ("scratch", "CIFAR-100\nfrom scratch"), ("pv_ft", "PlantVillage\nfine-tuned")]
RUN = {("ft", "baseline"): "baseline_ft", ("ft", "vca"): "vca_ft",
       ("scratch", "baseline"): "baseline_scratch", ("scratch", "vca"): "vca_scratch",
       ("pv_ft", "baseline"): "pv_baseline_ft", ("pv_ft", "vca"): "pv_vca_ft"}

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False, "savefig.dpi": 200,
})


def load_log(run):
    path = LOGS / run / "log.csv"
    if not path.exists():
        return None
    rows = {}
    for r in csv.DictReader(open(path)):
        rows[int(r["epoch"])] = r  # a resumed run may repeat an epoch: keep the last
    return [rows[e] for e in sorted(rows)]


def load_summary(run):
    path = LOGS / run / "summary.json"
    return json.load(open(path)) if path.exists() else None


def bar_label(ax, bars, fmt):
    for b in bars:
        ax.annotate(fmt.format(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9, color=INK)


def grouped_bars(ax, groups, key, fmt, ylabel):
    """groups: list of (label, {model: summary}, {model: has log}). Two bars per group, small gap between them."""
    w, gap = 0.36, 0.02
    for j, model in enumerate(("baseline", "vca")):
        xs = [i + (j - 0.5) * (w + gap) for i in range(len(groups))]
        hs = [g[1][model][key] if model in g[1] else np.nan for g in groups]
        bars = ax.bar(xs, hs, width=w, color=MODEL[model][1], label=MODEL[model][0])
        bar_label(ax, [b for b, h in zip(bars, hs) if not np.isnan(h)], fmt)
        for x, h, g in zip(xs, hs, groups):
            if np.isnan(h):
                ax.annotate("running" if g[2].get(model) else "not run", (x, 0), xytext=(0, 4),
                            textcoords="offset points", ha="center", va="bottom", fontsize=8.5,
                            color=INK2, rotation=90)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups])
    ax.set_xlim(-0.6, len(groups) - 0.4)  # keep both bar slots visible even when a run is missing
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)
    ax.margins(y=0.12)


def fig_curves():
    pairs = [(s, lbl) for s, lbl in SETTINGS[:2] if any(load_log(RUN[(s, m)]) for m in MODEL)]
    if not pairs:
        return None
    fig, axes = plt.subplots(2, len(pairs), figsize=(5.4 * len(pairs), 7.2), squeeze=False)
    for c, (s, lbl) in enumerate(pairs):
        for model, (name, color) in MODEL.items():
            run = RUN[(s, model)]
            rows = load_log(run)
            if not rows:
                continue
            done = load_summary(run) is not None
            ep = [int(r["epoch"]) for r in rows]
            for r_i, key in enumerate(("val_top1", "train_loss")):
                ax = axes[r_i, c]
                ys = [float(r[key]) for r in rows]
                ax.plot(ep, ys, color=color, linewidth=2, label=name + ("" if done else " (running)"))
                ax.annotate(f"{ys[-1]:.1f}{'%' if key == 'val_top1' else ''}", (ep[-1], ys[-1]),
                            xytext=(5, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
        axes[0, c].set_title(lbl.replace("\n", " "))
        axes[0, c].set_ylabel("Validation top-1 (%)")
        axes[1, c].set_ylabel("Training loss")
        axes[1, c].set_xlabel("Epoch")
        for ax in axes[:, c]:
            ax.margins(x=0.08)
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        axes[0, c].legend(loc="lower right")
    fig.tight_layout()
    return save(fig, "curves.png")


def setting_groups(summ):
    groups = [(lbl, {m: summ[RUN[(s, m)]] for m in MODEL if RUN[(s, m)] in summ},
               {m: load_log(RUN[(s, m)]) is not None for m in MODEL}) for s, lbl in SETTINGS]
    return [g for g in groups if g[1]]


def fig_test_accuracy(summ):
    groups = setting_groups(summ)
    if not groups:
        return None
    fig, ax = plt.subplots(figsize=(1.9 * len(groups) + 2.4, 4.2))
    grouped_bars(ax, groups, "test_top1", "{:.1f}%", "Test top-1 accuracy (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Test accuracy: standard attention vs Visual-Contrast Attention", pad=30)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2)
    fig.tight_layout()
    return save(fig, "test_accuracy.png")


def fig_efficiency(summ):
    groups = setting_groups(summ)
    if not groups:
        return None
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    grouped_bars(axes[0], groups, "mean_epoch_min", "{:.2f}", "Minutes per training epoch")
    grouped_bars(axes[1], groups, "peak_train_mem_gb", "{:.2f}", "Peak GPU memory in training (GB)")
    grouped_bars(axes[2], groups, "params_M", "{:.2f}", "Parameters (millions)")
    axes[0].set_title("Training time per epoch")
    axes[1].set_title("Training memory (batch 128)")
    axes[2].set_title("Model size")
    for ax in axes:
        ax.margins(y=0.15)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncols=2, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.5, 0.015, "Measured on an RTX 4060 Laptop GPU (8 GB), bf16, 224 px", ha="center",
             color=INK2, fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 0.92))
    return save(fig, "efficiency.png")


def cifar_names():
    meta = ROOT / "data/cifar-100-python/meta"
    return pickle.load(open(meta, "rb"))["fine_label_names"] if meta.exists() else None


def per_class_acc(run):
    p = np.load(LOGS / run / "test_predictions.npz")
    cm = p["confusion"]
    return np.diag(cm) / cm.sum(1).clip(min=1) * 100


def fig_per_class(summ, k=10):
    a, b = "baseline_ft", "vca_ft"
    if a not in summ or b not in summ:
        return None
    names = cifar_names() or [str(i) for i in range(100)]
    diff = per_class_acc(b) - per_class_acc(a)
    order = np.argsort(diff)
    losses = [i for i in order[:k] if diff[i] < 0]
    gains = [i for i in order[::-1][:k] if diff[i] > 0][::-1]
    idx = np.array(losses + gains, dtype=int)
    n_up, n_down = int((diff > 0).sum()), int((diff < 0).sum())
    fig, ax = plt.subplots(figsize=(7.5, 6.8))
    ys = np.arange(len(idx))
    vals = diff[idx]
    ax.barh(ys, vals, height=0.72, color=[ORANGE if v > 0 else BLUE for v in vals])
    for y, v in zip(ys, vals):
        ax.annotate(f"{v:+.0f}", (v, y), xytext=(4 if v > 0 else -4, 0), textcoords="offset points",
                    ha="left" if v > 0 else "right", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(ys, [names[i].replace("_", " ") for i in idx])
    ax.axvline(0, color=INK2, linewidth=1)
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.15)
    ax.set_xlabel("\u2190 DeiT-Tiny better        per-class test accuracy, VCA minus DeiT-Tiny (points)"
                  "        VCA better \u2192", fontsize=9)
    ax.set_title(f"CIFAR-100 fine-tuned: largest per-class differences\n"
                 f"VCA better on {n_up} classes, DeiT-Tiny better on {n_down}, tied on {100 - n_up - n_down}",
                 fontsize=10.5)
    fig.tight_layout()
    return save(fig, "per_class_cifar.png")


def fig_ablation(summ):
    runs = [(16, "vca_ft_t16"), (25, "vca_ft_t25"), (49, "vca_ft")]
    have = [(n, summ[r]) for n, r in runs if r in summ]
    if len(have) < 2:
        return None
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    xs = [str(n) for n, _ in have]
    bars = ax.bar(xs, [s["test_top1"] for _, s in have], width=0.55, color=ORANGE)
    bar_label(ax, bars, "{:.1f}%")
    if "baseline_ft" in summ:
        ax.axhline(summ["baseline_ft"]["test_top1"], color=BLUE, linewidth=2, linestyle="--")
        ax.annotate(f"DeiT-Tiny {summ['baseline_ft']['test_top1']:.1f}%", (1, summ["baseline_ft"]["test_top1"]),
                    xycoords=("axes fraction", "data"), xytext=(-4, 4), textcoords="offset points",
                    ha="right", fontsize=9, color=INK)
    lo = min(s["test_top1"] for _, s in have)
    ax.set_ylim(max(0, lo - 10), 100)
    ax.set_xlabel("Contrast tokens per stream (n)")
    ax.set_ylabel("Test top-1 accuracy (%)")
    ax.set_title("Ablation: contrast tokens\n(CIFAR-100, fine-tuned)")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return save(fig, "ablation_tokens.png")


def fig_confusion(summ):
    runs = [r for r in ("pv_baseline_ft", "pv_vca_ft") if r in summ]
    if not runs:
        return None
    fig, axes = plt.subplots(1, len(runs), figsize=(8.2 * len(runs), 7.6), squeeze=False)
    for ax, run in zip(axes[0], runs):
        p = np.load(LOGS / run / "test_predictions.npz")
        cm, classes = p["confusion"], [str(c) for c in p["classes"]]
        norm = cm / cm.sum(1, keepdims=True).clip(min=1) * 100
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=100)
        for i in range(len(cm)):
            for j in range(len(cm)):
                if cm[i, j]:
                    ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6.5,
                            color="white" if norm[i, j] > 55 else INK)
        ax.set_xticks(range(len(classes)), classes, rotation=90, fontsize=7.5)
        ax.set_yticks(range(len(classes)), classes, fontsize=7.5)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.grid(False)
        m = "vca" if "vca" in run else "baseline"
        ax.set_title(f"{MODEL[m][0]}: test top-1 {summ[run]['test_top1']:.2f}%")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.text(0.5, 0.012, "PlantVillage test set, counts (colour = % of the true class)", ha="center", color=INK2, fontsize=9)
    return save(fig, "confusion_plantvillage.png")


def tables(summ):
    cols = [("Run", "name"), ("Model", None), ("Setting", None), ("Params (M)", "params_M"),
            ("Test top-1 (%)", "test_top1"), ("Test top-5 (%)", "test_top5"),
            ("Macro F1 (%)", "test_macro_f1"), ("Best val top-1 (%)", "best_val_top1"),
            ("Epochs", "epochs"), ("Min / epoch", "mean_epoch_min"), ("Peak mem (GB)", "peak_train_mem_gb")]
    label = {v: k for k, v in RUN.items()}
    order = [r for r in RUN.values() if r in summ] + sorted(r for r in summ if r not in label)
    rows = []
    for run in order:
        s = summ[run]
        if run in label:
            setting = dict(SETTINGS).get(label[run][0], "").replace("\n", ", ")
        elif run.startswith("pv_leaf"):
            setting = "PlantVillage, fine-tuned, split leaf by leaf"
        elif run.endswith("_s2"):
            setting = f"CIFAR-100, from scratch (seed {s.get('seed', 43)})"
        else:
            setting = f"CIFAR-100, fine-tuned (ablation, n={s['model'].get('vct_num')})"
        model = MODEL[s["model"]["type"]][0]
        rows.append([s["name"], model, setting] + [s[k] for _, k in cols[3:]])
    with open(ROOT / "results/results_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([c for c, _ in cols])
        w.writerows(rows)
    md = ["| " + " | ".join(c for c, _ in cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(v) for v in r) + " |" for r in rows]
    (ROOT / "results/results_table.md").write_text(
        "# Results (generated by scripts/make_figures.py)\n\n" + "\n".join(md) + "\n", encoding="utf-8")
    return len(rows)


def save(fig, name):
    path = FIGS / name
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    summ = {}
    for d in sorted(LOGS.iterdir()):
        s = load_summary(d.name) if d.is_dir() else None
        if s and not s.get("smoke"):
            summ[d.name] = s
    print("Finished runs:", ", ".join(summ) or "none")
    for fn in (fig_curves, lambda: fig_test_accuracy(summ), lambda: fig_efficiency(summ),
               lambda: fig_per_class(summ), lambda: fig_ablation(summ), lambda: fig_confusion(summ)):
        out = fn()
        if out:
            print("Saved", out.relative_to(ROOT))
    print(f"Saved results/results_table.md and .csv ({tables(summ)} runs)")


if __name__ == "__main__":
    main()
