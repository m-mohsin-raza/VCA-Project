# Visual-Contrast Attention for Efficient Vision Transformers

Deep Learning semester project. Muhammad Mohsin Raza (243262), Saad (2600555).
Supervisor: Dr. Tahir Akram.

We compare standard DeiT-Tiny with VCA-DeiT-Tiny (Visual-Contrast Attention,
NeurIPS 2025) on CIFAR-100 and a 17-class PlantVillage subset: accuracy, speed,
memory and Grad-CAM visualizations.

## Results

Test top-1 accuracy:

| Setting | DeiT-Tiny | VCA-DeiT-Tiny | Difference |
|---|---|---|---|
| CIFAR-100, from scratch (mean of 2 seeds) | 53.4% | **62.8%** | +9.4 |
| CIFAR-100, fine-tuned from ImageNet weights | **85.41%** | 79.34% | -6.1 |
| PlantVillage, fine-tuned, split photo by photo | **99.51%** | 98.82% | -0.7 |
| PlantVillage, fine-tuned, split leaf by leaf (stricter) | **98.61%** | 97.89% | -0.7 |

- **From scratch, VCA wins clearly.** The lead is +10.4 points with seed 42 and +8.4 with seed 43.
- **Fine-tuned, VCA loses.** The likely reason is that the ImageNet weights were trained for
  standard attention, and VCA's extra parameters start from random values.
- **Why two PlantVillage splits?** The dataset has about 4 photos of each leaf. In our first split, 97% of the
  test photos covered by the dataset's leaf map (1,959 of 2,011) show a leaf that is also in training, which makes
  the test too easy. In the second split all photos of a leaf stay on one side. Quote the second one as the fair score.
- **Ablation:** 49 contrast tokens (the paper's default) gives 79.34%, against 76.42% with 25 and 77.20% with 16.

![Test accuracy in each setting](results/figures/test_accuracy.png)

![Validation accuracy and training loss per epoch](results/figures/curves.png)

Both figures show the seed-42 runs.

### Speed and memory (inference, RTX 4060 Laptop)

| Image size | Model | GFLOPs | Images/s | Peak memory (GB) |
|---|---|---|---|---|
| 224 px | DeiT-Tiny, standard attention | 1.26 | 1,239 | 0.12 |
| 224 px | DeiT-Tiny, PyTorch fused attention | 1.26 | **1,619** | 0.09 |
| 224 px | VCA-DeiT-Tiny | 1.24 | 844 | 0.12 |
| 768 px | DeiT-Tiny, standard attention | 37.11 | 42 | 5.27 |
| 768 px | DeiT-Tiny, PyTorch fused attention | 37.11 | **195** | 0.77 |
| 768 px | VCA-DeiT-Tiny | **14.51** | 122 | 0.97 |

VCA overtakes standard attention from 384 px upwards, but PyTorch's optimized (fused)
attention kernel is the fastest at every size tested.

![Speed, memory and FLOPs by image size](results/figures/benchmark_resolution.png)

### Where the models look

![Grad-CAM on PlantVillage leaves](results/figures/gradcam_pv_baseline_ft_vs_pv_vca_ft.png)

### Limitations

- VCA also adds a small 3x3 convolution. We tested VCA as a whole, so we cannot say how much of its from-scratch
  lead comes from the contrast idea and how much from this convolution.
- The leaf map does not cover every PlantVillage photo. For the others, the leaf split keeps blocks of
  neighbouring file numbers together, which can still separate a few leaves at the block borders.
- The PlantVillage figures and the demo use the models from the first (photo by photo) split.
- Only the from-scratch comparison was repeated with a second seed; every other result is a single run.
- Models were trained for 10 to 50 epochs on one laptop GPU, so the numbers are not comparable with the paper's ImageNet results.

All runs: [results/results_table.md](results/results_table.md). All figures: [results/figures/](results/figures/).

## Setup (Windows, NVIDIA GPU)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\sanity_check.py
```

CIFAR-100 downloads automatically on the first run. For PlantVillage, fetch only the three crops we use:

```powershell
git clone --depth 1 --filter=blob:none --no-checkout https://github.com/spMohanty/PlantVillage-Dataset.git data/plantvillage_repo
git -C data/plantvillage_repo sparse-checkout set --no-cone "raw/color/Tomato___*/" "raw/color/Potato___*/" "raw/color/Corn_(maize)___*/"
git -C data/plantvillage_repo checkout
```

## Run experiments

Each run resumes automatically from its last checkpoint if interrupted. Add `--smoke` for a 1-minute test.

| Order | Command | Purpose | Approx. time (RTX 4060 Laptop) |
|---|---|---|---|
| 1 | `.\.venv\Scripts\python.exe scripts\train.py --config configs\baseline_ft.yaml` | Baseline, fine-tuned | ~20–30 min |
| 2 | `.\.venv\Scripts\python.exe scripts\train.py --config configs\vca_ft.yaml` | VCA, fine-tuned (main result) | ~40 min |
| 3 | `.\.venv\Scripts\python.exe scripts\train.py --config configs\baseline_scratch.yaml` | Baseline from scratch | ~45 min |
| 4 | `.\.venv\Scripts\python.exe scripts\train.py --config configs\vca_scratch.yaml` | VCA from scratch | ~1 h 45 min |
| 4b | `...train.py --config configs\baseline_scratch_s2.yaml` / `vca_scratch_s2.yaml` | From scratch, second seed | same as 3 and 4 |
| 5 | `...train.py --config configs\vca_ft_t25.yaml` / `vca_ft_t16.yaml` | Ablation: contrast tokens | ~40 min each |
| 6 | `.\.venv\Scripts\python.exe scripts\prepare_plantvillage.py` (once), then `...train.py --config configs\pv_baseline_ft.yaml` and `pv_vca_ft.yaml` | PlantVillage extension (17 classes) | ~5 min + ~25 min |
| 6b | `git -C data/plantvillage_repo show HEAD:leaf-map.json > data/leaf-map.json` (in Git Bash), `scripts\check_leaf_overlap.py`, `scripts\make_leaf_split.py`, then `...train.py --config configs\pv_leaf_baseline_ft.yaml` and `pv_leaf_vca_ft.yaml` | PlantVillage, split leaf by leaf | ~15 min |
| 7 | `.\.venv\Scripts\python.exe scripts\benchmark.py` (GPU must be idle) | Speed / memory / FLOPs vs resolution | ~10 min |
| 8 | `.\.venv\Scripts\python.exe scripts\gradcam.py --runs baseline_ft vca_ft` | Grad-CAM figure (also works for the `scratch` and `pv_` pairs) | ~1 min |
| 9 | `.\.venv\Scripts\python.exe scripts\make_figures.py` (CPU, safe during training) | Result graphs + `results/results_table.md` | ~10 s |

Results per run: `results/logs/<name>/summary.json` (test accuracy, macro F1, time, memory),
`log.csv` (per epoch), TensorBoard (`.\.venv\Scripts\tensorboard.exe --logdir results\logs`).

## Demo page

Three tabs: upload a tomato, potato or corn leaf photo and compare both models' answers and heatmaps;
see each step inside the models on that photo; browse all results.
Double-click `run_demo.bat`, or run:

```powershell
.\.venv\Scripts\python.exe demo\app.py --open
```

It opens http://127.0.0.1:7860, runs only on this computer and works offline. It needs the trained
PlantVillage checkpoints (`pv_baseline_ft` and `pv_vca_ft`, row 6 above), which are not in git.

## Layout

| Folder | Contents |
|---|---|
| `src/models/` | `vca_deit_official.py` (authors' code, unmodified), `vca.py` (our builders + weight transfer) |
| `src/data/` | Data loading |
| `scripts/` | Sanity check, training, evaluation, benchmarks |
| `demo/` | Leaf disease demo page (Gradio) and example images |
| `configs/` | One config file per experiment |
| `results/` | Logs, checkpoints (not in git), figures |
| `report/` | Report and slides |

## Credits

`src/models/vca_deit_official.py` is from the official repository
https://github.com/LeapLabTHU/LinearDiff (commit 3fb5ee1), kept unmodified.
Paper: *Linear Differential Vision Transformer: Learning Visual Contrasts via
Pairwise Differentials*, NeurIPS 2025, arXiv:2511.00833.

PlantVillage images: https://github.com/spMohanty/PlantVillage-Dataset (Hughes and Salathé, arXiv:1511.08060).
