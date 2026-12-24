"""Second PlantVillage split, made leaf by leaf instead of photo by photo.

PlantVillage has about 4 photos of each leaf. In a photo-by-photo split most test leaves also
appear in training, which makes the test too easy. Here all photos of a leaf go to one side:
  - photos in the dataset's leaf-map.json are grouped by their leaf;
  - for the others, photos of one leaf have neighbouring numbers in the file name, so blocks of
    40 neighbouring numbers are kept together;
  - exact copies are kept together too.

    .venv\\Scripts\\python.exe scripts\\make_leaf_split.py      (needs data/leaf-map.json, see check_leaf_overlap.py)
Output: data/plantvillage_leaf_split.pt (one 0/1/2 = train/val/test value per cached photo)
"""
import hashlib
import json
import re
from collections import defaultdict

import numpy as np
import torch

from check_leaf_overlap import ROOT, leaf_id
from prepare_plantvillage import SPLIT, SRC

BLOCK, SEED = 40, 0


def block_id(file):
    name = file.stem.split("___")[-1].lower()
    m = re.match(r"^(.*?)\s(\d+)", name) or re.match(r"^(.*?)(\d+)", name)  # "GHLB2 Leaf 8556" -> 8556
    return f"{m.group(1)}#{int(m.group(2)) // BLOCK}"


def main():
    d = torch.load(ROOT / "data/plantvillage_224.pt", weights_only=False, mmap=True)
    leaf_map = json.loads((ROOT / "data/leaf-map.json").read_text(encoding="utf-8"))
    y = d["y"].numpy()
    leaves, groups = [], []
    for c, folder in enumerate(sorted(p for p in SRC.iterdir() if p.is_dir())):
        for f in sorted(p for p in folder.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")):
            leaves.append(leaf_id(leaf_map, folder.name, f))
            groups.append(leaves[-1] or f"{c}:{block_id(f)}")
    assert len(groups) == len(y)

    parent = {g: g for g in groups}  # merge groups that share an exact copy of a photo (same class only)

    def root(g):
        while parent[g] != g:
            g = parent[g]
        return g

    hashes = [hashlib.md5(x.numpy().tobytes()).digest() for x in d["x"]]
    first = {}
    for i, h in enumerate(hashes):
        j = first.setdefault(h, i)
        if y[i] == y[j]:
            parent[root(groups[i])] = root(groups[j])
    groups = [root(g) for g in groups]

    rng = np.random.default_rng(SEED)
    split = np.full(len(y), 2, dtype=np.int8)
    for c in range(len(d["classes"])):
        members = defaultdict(list)
        for i in np.flatnonzero(y == c):
            members[groups[i]].append(i)
        names, n, done = sorted(members), (y == c).sum(), 0
        for k in rng.permutation(len(names)):
            photos = members[names[k]]
            split[photos] = 0 if done < SPLIT[0] * n else 1 if done < (SPLIT[0] + SPLIT[1]) * n else 2
            done += len(photos)
        print(f"{len(names):4d} groups, train/val/test {[int(((y == c) & (split == s)).sum()) for s in range(3)]}  "
              f"{d['classes'][c]}")

    train = {g for g, s in zip(leaves, split) if g and s == 0}
    held = [g for g, s in zip(leaves, split) if g and s > 0]
    copies = {h for h, s in zip(hashes, split) if s == 0} & {h for h, s in zip(hashes, split) if s > 0}
    print(f"train/val/test: {[int((split == s).sum()) for s in range(3)]}")
    print(f"val/test photos whose mapped leaf is in training: {sum(g in train for g in held)} of {len(held)}; "
          f"exact copies across the split: {len(copies)}")
    torch.save(torch.from_numpy(split), ROOT / "data/plantvillage_leaf_split.pt")

    # How safe are the number blocks? Try them on the photos where the true leaf is known.
    known = defaultdict(set)
    for c, folder in enumerate(sorted(p for p in SRC.iterdir() if p.is_dir())):
        for f in folder.iterdir():
            if leaf := leaf_id(leaf_map, folder.name, f):
                known[leaf].add(block_id(f))
    cut = sum(len(b) > 1 for b in known.values())
    print(f"check of the number blocks: {cut} of {len(known)} known leaves would be cut by a block border")


if __name__ == "__main__":
    main()
