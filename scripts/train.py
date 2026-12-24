"""Train and evaluate DeiT-Tiny or VCA-DeiT-Tiny on CIFAR-100 or PlantVillage (set data.dataset in the config).

Usage (from the project root):
    .venv\\Scripts\\python.exe scripts\\train.py --config configs\\baseline_ft.yaml
    .venv\\Scripts\\python.exe scripts\\train.py --config configs\\vca_ft.yaml --smoke   # 1-epoch quick test

Outputs, per run name:
    results/logs/<name>/        config.yaml, log.csv, TensorBoard events, summary.json,
                                test_predictions.npz (labels, predictions, confusion matrix)
    results/checkpoints/<name>/ last.pt (resumes automatically), best.pt (best validation accuracy)
"""
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from timm.data import Mixup
from timm.loss import SoftTargetCrossEntropy
from torch.utils.tensorboard import SummaryWriter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.cifar import GPUAugment, batches, load_cifar100, to_model_input  # noqa: E402
from src.data.plantvillage import load_plantvillage  # noqa: E402
from src.models.vca import build_baseline, build_vca, count_params, load_deit_into_vca  # noqa: E402


def load_data(cfg, device):
    """Returns ({split: (images uint8, labels)}, class names). CIFAR-100 lives on the GPU;
    PlantVillage stays in CPU memory and is copied to the GPU batch by batch."""
    name = cfg["data"].get("dataset", "cifar100")
    if name == "cifar100":
        import torchvision
        classes = torchvision.datasets.CIFAR100(ROOT / "data", train=False, download=False).classes
        return load_cifar100(ROOT / "data", val_size=cfg["data"]["val_size"], device=device), classes
    if name == "plantvillage":
        split = cfg["data"].get("split_file")
        return load_plantvillage(ROOT / "data/plantvillage_224.pt", ROOT / split if split else None)
    raise ValueError(f"unknown dataset {name}")


def build_model(cfg, num_classes):
    m = cfg["model"]
    img, dp = cfg["data"]["img_size"], m.get("drop_path", 0.0)
    if m["type"] == "baseline":
        model = build_baseline(num_classes, pretrained=m["pretrained"], img_size=img, drop_path=dp)
        return model, "all layers pretrained (except head)" if m["pretrained"] else "random init"
    if m["type"] == "vca":
        model = build_vca(num_classes, vct_num=m.get("vct_num", 49), img_size=img, drop_path=dp)
        if m["pretrained"]:
            missing, unexpected = load_deit_into_vca(model, num_classes)
            assert not unexpected, f"unexpected keys in weight transfer: {unexpected}"
            return model, f"DeiT weights transferred, {len(missing)} VCA/head tensors random"
        return model, "random init"
    raise ValueError(f"unknown model type {m['type']}")


def param_groups(model, weight_decay):
    """No weight decay for biases, norms, and embedding-like tokens."""
    skip = {"pos_embed", "cls_token", "dist_token"}
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or name in skip or name.endswith(("e_pos", "e_neg")):
            no_decay.append(p)
        else:
            decay.append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def lr_at(step, total, warmup, base_lr, min_lr):
    if step < warmup:
        return base_lr * (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * t))


@torch.no_grad()
def evaluate(model, x, y, cfg, dtype):
    model.eval()
    total_loss, preds, top5_hits = 0.0, [], 0
    for xb, yb in batches(x, y, cfg["train"]["eval_batch_size"], shuffle=False):
        xb, yb = xb.to("cuda", non_blocking=True), yb.to("cuda", non_blocking=True)  # no-op if already on GPU
        with torch.autocast("cuda", dtype=dtype):
            out = model(to_model_input(xb, cfg["data"]["img_size"]))
        out = out.float()
        total_loss += F.cross_entropy(out, yb, reduction="sum").item()
        preds.append(out.argmax(1))
        top5_hits += (out.topk(5, dim=1).indices == yb[:, None]).any(1).sum().item()
    preds = torch.cat(preds)
    y = y.to(preds.device)
    n = len(y)
    return {"loss": total_loss / n, "top1": (preds == y).float().mean().item() * 100,
            "top5": top5_hits / n * 100}, preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--smoke", action="store_true", help="tiny subset, 1 epoch, to check everything runs")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    t = cfg["train"]
    name = cfg["name"] + ("_smoke" if args.smoke else "")
    log_dir, ckpt_dir = ROOT / "results/logs" / name, ROOT / "results/checkpoints" / name
    log_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    yaml.safe_dump(cfg, open(log_dir / "config.yaml", "w"), sort_keys=False)

    torch.manual_seed(t["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    dtype = torch.bfloat16 if t.get("amp_dtype", "bf16") == "bf16" else torch.float16

    data, class_names = load_data(cfg, device)
    num_classes = len(class_names)
    xtr, ytr = data["train"]
    xval, yval = data["val"]
    xte, yte = data["test"]
    epochs = t["epochs"]
    if args.smoke:
        xtr, ytr, xval, yval, xte, yte = xtr[:1024], ytr[:1024], xval[:512], yval[:512], xte[:512], yte[:512]
        epochs = 1

    model, init_note = build_model(cfg, num_classes)
    model = model.to(device)
    n_params = count_params(model)
    print(f"[{name}] {cfg['model']['type']} | {n_params / 1e6:.3f}M params | {init_note}")
    print(f"[{name}] {cfg['data'].get('dataset', 'cifar100')}, {num_classes} classes | train {len(xtr)} / "
          f"val {len(xval)} / test {len(xte)} images at {cfg['data']['img_size']}px")

    opt = torch.optim.AdamW(param_groups(model, t["weight_decay"]), lr=t["lr"], betas=(0.9, 0.999))
    aug = GPUAugment(randaugment=cfg["data"].get("randaugment", True), pad=cfg["data"].get("crop_pad", 4))
    mix = Mixup(mixup_alpha=t["mixup"], cutmix_alpha=t["cutmix"], prob=t["mix_prob"],
                label_smoothing=t["label_smoothing"], num_classes=num_classes) if t["mix_prob"] > 0 else None
    criterion = SoftTargetCrossEntropy() if mix else torch.nn.CrossEntropyLoss(label_smoothing=t["label_smoothing"])

    bs = t["batch_size"]
    steps_per_epoch = len(xtr) // bs
    total_steps, warmup_steps = epochs * steps_per_epoch, int(t["warmup_epochs"] * steps_per_epoch)

    start_epoch, best_top1 = 0, 0.0
    last_path = ckpt_dir / "last.pt"
    if last_path.exists() and not args.smoke:
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_epoch, best_top1 = ck["epoch"] + 1, ck["best_top1"]
        torch.set_rng_state(ck["rng_cpu"].cpu())  # map_location moved these to the GPU; RNG states must be CPU tensors
        torch.cuda.set_rng_state(ck["rng_cuda"].cpu())
        print(f"[{name}] resumed from epoch {start_epoch} (best val top-1 {best_top1:.2f}%)")

    writer = SummaryWriter(log_dir)
    csv_path = log_dir / "log.csv"
    new_csv = not csv_path.exists() or start_epoch == 0
    csv_file = open(csv_path, "w" if new_csv else "a", newline="")
    log = csv.writer(csv_file)
    if new_csv:
        log.writerow(["epoch", "lr", "train_loss", "val_loss", "val_top1", "val_top5", "epoch_sec", "peak_mem_gb"])

    gen = torch.Generator(device=xtr.device).manual_seed(t["seed"])  # same device as the data
    if start_epoch > 0:
        if "rng_shuffle" in ck:
            gen.set_state(ck["rng_shuffle"].cpu())
        else:  # checkpoint from before the shuffle state was saved: avoid replaying epoch 1's order
            gen.manual_seed(t["seed"] + start_epoch)
    for epoch in range(start_epoch, epochs):
        model.train()
        torch.cuda.reset_peak_memory_stats()
        t0, run_loss, seen = time.time(), 0.0, 0
        for i, (xb, yb) in enumerate(batches(xtr, ytr, bs, shuffle=True, generator=gen, drop_last=True)):
            step = epoch * steps_per_epoch + i
            lr = lr_at(step, total_steps, warmup_steps, t["lr"], t["min_lr"])
            for g in opt.param_groups:
                g["lr"] = lr
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            x = to_model_input(aug(xb), cfg["data"]["img_size"])
            target = yb
            if mix:
                x, target = mix(x, yb)
            with torch.autocast("cuda", dtype=dtype):
                loss = criterion(model(x).float(), target)
            if not torch.isfinite(loss):
                raise RuntimeError(f"loss became {loss.item()} at epoch {epoch}, step {i}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if t.get("grad_clip"):
                torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            opt.step()
            run_loss += loss.item() * len(yb)
            seen += len(yb)
        torch.cuda.synchronize()
        epoch_sec = time.time() - t0
        peak = torch.cuda.max_memory_allocated() / 1024 ** 3

        val, _ = evaluate(model, xval, yval, cfg, dtype)
        train_loss = run_loss / seen
        log.writerow([epoch + 1, f"{lr:.2e}", f"{train_loss:.4f}", f"{val['loss']:.4f}", f"{val['top1']:.2f}",
                      f"{val['top5']:.2f}", f"{epoch_sec:.1f}", f"{peak:.2f}"])
        csv_file.flush()
        for k, v in {"train/loss": train_loss, "val/loss": val["loss"], "val/top1": val["top1"],
                     "val/top5": val["top5"], "lr": lr, "time/epoch_sec": epoch_sec}.items():
            writer.add_scalar(k, v, epoch + 1)
        is_best = val["top1"] > best_top1
        best_top1 = max(best_top1, val["top1"])
        print(f"[{name}] epoch {epoch + 1}/{epochs} | train loss {train_loss:.3f} | val loss {val['loss']:.3f} "
              f"| val top-1 {val['top1']:.2f}% top-5 {val['top5']:.2f}% | {epoch_sec / 60:.1f} min | "
              f"{peak:.2f} GB{' | best' if is_best else ''}")

        ck = {"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch, "best_top1": best_top1,
              "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state(), "rng_shuffle": gen.get_state(), "config": cfg}
        torch.save(ck, ckpt_dir / "last.tmp")
        (ckpt_dir / "last.tmp").replace(last_path)
        if is_best:
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_top1": val["top1"], "config": cfg},
                       ckpt_dir / "best.pt")

    csv_file.close()
    writer.close()

    # Final test evaluation with the best-validation checkpoint
    best = torch.load(ckpt_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best["model"])
    test, preds = evaluate(model, xte, yte, cfg, dtype)
    y_true, y_pred = yte.cpu().numpy(), preds.cpu().numpy()
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    np.savez_compressed(log_dir / "test_predictions.npz", y_true=y_true, y_pred=y_pred, confusion=cm,
                        classes=np.array(class_names))

    rows = list(csv.DictReader(open(csv_path)))
    summary = {
        "name": name, "model": cfg["model"], "params_M": round(n_params / 1e6, 3),
        "best_epoch": best["epoch"] + 1, "best_val_top1": round(best["val_top1"], 2),
        "test_top1": round(test["top1"], 2), "test_top5": round(test["top5"], 2),
        "test_macro_precision": round(p * 100, 2), "test_macro_recall": round(r * 100, 2),
        "test_macro_f1": round(f1 * 100, 2),
        "mean_epoch_min": round(np.mean([float(x["epoch_sec"]) for x in rows]) / 60, 2),
        "peak_train_mem_gb": max(float(x["peak_mem_gb"]) for x in rows),
        "epochs": epochs, "smoke": args.smoke,
    }
    json.dump(summary, open(log_dir / "summary.json", "w"), indent=2)
    print(f"[{name}] TEST top-1 {summary['test_top1']}% | top-5 {summary['test_top5']}% | "
          f"macro F1 {summary['test_macro_f1']}% (best epoch {summary['best_epoch']})")


if __name__ == "__main__":
    main()
