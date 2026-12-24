"""PlantVillage check: how many test photos show a leaf that is also in the training set?

PlantVillage has several photos of the same leaf, and our split was made photo by photo.
This uses the dataset's own leaf-map.json to find such photos and re-scores both saved runs
on the test photos whose leaf was never seen in training. No retraining, no GPU.

First, once:   git -C data/plantvillage_repo show HEAD:leaf-map.json > data/leaf-map.json   (use Git Bash)
Then:          .venv\\Scripts\\python.exe scripts\\check_leaf_overlap.py
Output:        results/leaf_overlap.json
"""
import json
from pathlib import Path

import numpy as np

from prepare_plantvillage import SEED, SPLIT, SRC

ROOT = Path(__file__).resolve().parents[1]
RUNS = {"DeiT-Tiny": "pv_baseline_ft", "VCA-DeiT-Tiny": "pv_vca_ft"}


def leaf_id(leaf_map, folder, file):
    """Leaf label of a photo, or None if the map does not list it for this class."""
    key = file.stem.split("___")[-1].replace("_final_masked", "").strip().lower()
    hits = [h for h in leaf_map.get(key, []) if h.split(":::")[0].lower() == folder.lower()]
    return hits[0].lower() if len(set(hits)) == 1 else None


def main():
    leaf_map = json.loads((ROOT / "data/leaf-map.json").read_text(encoding="utf-8"))
    rng = np.random.default_rng(SEED)  # same steps as prepare_plantvillage.py, so the same split
    leaves, split, labels = [], [], []
    for c, d in enumerate(sorted(d for d in SRC.iterdir() if d.is_dir())):
        files = sorted(p for p in d.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        order = rng.permutation(len(files))
        n_tr, n_va = int(SPLIT[0] * len(files)), int(SPLIT[1] * len(files))
        part = np.empty(len(files), dtype=np.int8)
        part[order[:n_tr]], part[order[n_tr:n_tr + n_va]], part[order[n_tr + n_va:]] = 0, 1, 2
        found = [leaf_id(leaf_map, d.name, f) for f in files]
        print(f"{sum(f is not None for f in found):5d} of {len(files):5d} photos in the leaf map  {d.name}")
        leaves += found
        split += part.tolist()
        labels += [c] * len(files)
    split, labels = np.array(split), np.array(labels)
    train_leaves = {leaf for leaf, s in zip(leaves, split) if s == 0 and leaf}
    test = np.flatnonzero(split == 2)
    known = np.array([leaves[i] is not None for i in test])
    seen = np.array([leaves[i] in train_leaves for i in test])
    groups = {"all test photos": np.ones(len(test), bool), "leaf also in training": seen,
              "leaf not in training": known & ~seen, "leaf unknown": ~known}
    out = {}
    for name, mask in groups.items():
        out[name] = {"photos": int(mask.sum())}
        for model, run in RUNS.items():
            z = np.load(ROOT / f"results/logs/{run}/test_predictions.npz")
            assert (z["y_true"] == labels[test]).all(), "split does not match the saved predictions"
            ok = z["y_pred"] == z["y_true"]
            out[name][model] = {"errors": int((~ok[mask]).sum()), "accuracy": round(float(ok[mask].mean() * 100), 2)}
        print(name, out[name])
    (ROOT / "results/leaf_overlap.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
