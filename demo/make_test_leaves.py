"""One-time: save 3 test-set leaves per class to demo/test_leaves/, for trying the upload button.

The models never trained on these images. The file name gives the correct answer.
    .venv\\Scripts\\python.exe demo\\make_test_leaves.py
"""
import json
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "demo/test_leaves"
PER_CLASS = 3


def main():
    d = torch.load(ROOT / "data/plantvillage_224.pt", weights_only=False, mmap=True)
    test = torch.nonzero(d["split"] == 2).flatten().numpy()
    y = d["y"].numpy()[test]
    rng = np.random.default_rng(1)
    OUT.mkdir(exist_ok=True)
    labels = {}
    for c, name in enumerate(d["classes"]):
        name = name.replace("Cercospora leaf spot Gray leaf spot", "Gray leaf spot").replace("Tomato: Tomato", "Tomato:")
        safe = re.sub(r"[^A-Za-z]+", "_", name).strip("_")
        for n, i in enumerate(rng.choice(np.flatnonzero(y == c), PER_CLASS, replace=False), 1):
            file = f"{safe}_{n}.png"
            Image.fromarray(d["x"][int(test[i])].permute(1, 2, 0).numpy()).save(OUT / file)
            labels[file] = name
    (OUT / "labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")
    print(f"Saved {len(list(OUT.glob('*.png')))} leaves to {OUT}")


if __name__ == "__main__":
    main()
