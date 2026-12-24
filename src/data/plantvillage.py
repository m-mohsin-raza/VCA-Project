"""PlantVillage subset loader (cache made by scripts/prepare_plantvillage.py).

Images (uint8, 224x224) stay in CPU memory (~3.4 GB, too large to keep on an 8 GB GPU
next to training); each batch is copied to the GPU by the training loop.
"""
from pathlib import Path

import torch


class PhotoView:
    """Part of the photo cache, read from disk when a batch is needed (saves several GB of memory)."""
    device = torch.device("cpu")

    def __init__(self, x, index):
        self.x, self.index = x, index

    def __len__(self):
        return len(self.index)

    def __getitem__(self, j):
        return PhotoView(self.x, self.index[j]) if isinstance(j, slice) else self.x[self.index[j]]


def load_plantvillage(path="data/plantvillage_224.pt", split_file=None):
    """split_file: use another train/val/test split, e.g. the leaf-by-leaf one from scripts/make_leaf_split.py."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run scripts/prepare_plantvillage.py first.")
    if split_file:
        d, split = torch.load(path, weights_only=False, mmap=True), torch.load(split_file)
        parts = {n: torch.nonzero(split == i).flatten() for i, n in enumerate(("train", "val", "test"))}
        return {n: (PhotoView(d["x"], idx), d["y"][idx]) for n, idx in parts.items()}, d["classes"]
    d = torch.load(path, weights_only=False)
    out = {}
    for i, name in enumerate(("train", "val", "test")):
        m = d["split"] == i
        # Not pinned: pinning 3+ GB fails on Windows ("resource already mapped"); a 19 MB batch copy is cheap.
        out[name] = (d["x"][m], d["y"][m])
    return out, d["classes"]
