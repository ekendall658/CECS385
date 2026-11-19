"""Shared fine-tuning + evaluation script for every experiment cell.

One run = one (architecture, init, split, label fraction, seed). Everything else
(augmentation, schedule, loss, epochs, selection rule) is identical across runs,
so the only things that differ between cells are the factors you manipulate.

Examples
--------
# smoke test (tiny, 1 epoch, no pretrained download):
python train.py --arch resnet18 --init scratch --smoke

# 2x2 cells (primary, case-wise split, 100% labels):
python train.py --arch resnet18  --init imagenet --seed 0
python train.py --arch deit_tiny --init imagenet --seed 0
python train.py --arch resnet18  --init ckpt/ssl_resnet18.pt  --seed 0
python train.py --arch deit_tiny --init ckpt/ssl_deit_tiny.pt --seed 0

# RQ2 (label fraction) and RQ3 (random frame-level split):
python train.py --arch resnet18 --init imagenet --label_frac 0.25 --seed 0
python train.py --arch resnet18 --init imagenet --split random --seed 0

# trivial baseline (predict "no lesion" everywhere):
python train.py --majority_baseline

Outputs go to runs/<arch>__<init>__<split>__fracNN__seedN/ :
config.json, metrics.json, history.csv, val_preds.csv, test_preds.csv
(+ best.pt only with --save_ckpt). Finished runs are skipped unless --force.

SSL checkpoints: a torch state_dict of the backbone (optionally nested under the
key "backbone", "state_dict" or "model"), with timm parameter names. The
classification head is ignored and re-initialised.
"""
import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from common import CV_FOLDS, OUT_DIR

# Short names -> timm model names (pretrained tags pinned to the classic weights).
ARCHS = {
    "resnet18": "resnet18.tv_in1k",                 # ~11.2M params
    "deit_tiny": "deit_tiny_patch16_224.fb_in1k",   # ~5.5M params
}
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CROP = 224


# ------------------------------------------------------------------ args
def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", default="resnet18", help=f"{list(ARCHS)} or any timm name")
    p.add_argument("--init", default="imagenet",
                   help="'imagenet', 'scratch', or path to an SSL backbone checkpoint")
    p.add_argument("--split", default="case", choices=["case", "random"])
    p.add_argument("--cv_fold", type=int, default=None,
                   help="use case-wise 5-fold CV: this fold is test, next fold is val")
    p.add_argument("--label_frac", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--accum", type=int, default=1, help="gradient accumulation steps")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--class_weight_power", type=float, default=1.0,
                   help="class weight = (N/(2*n_c))**power; 0 disables weighting")
    p.add_argument("--use_neg_keep", action="store_true",
                   help="train only on the stride-thinned negatives (neg_keep flag)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--runs_dir", default="runs")
    p.add_argument("--tag", default=None, help="override the init label in the run name")
    p.add_argument("--save_ckpt", action="store_true")
    p.add_argument("--majority_baseline", action="store_true")
    p.add_argument("--smoke", action="store_true", help="tiny quick run for debugging")
    p.add_argument("--force", action="store_true")
    p.add_argument("--allow_local", action="store_true",
                   help="skip the check that outputs go to Google Drive on Colab")
    return p.parse_args()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


# ------------------------------------------------------------------ data
class FrameDS(Dataset):
    def __init__(self, df, tf):
        self.paths = [str(OUT_DIR / p) for p in df.path]
        self.y = df.label.values.astype(np.int64)
        self.tf = tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            x = self.tf(im.convert("RGB"))
        return x, int(self.y[i])


def make_transforms():
    train = T.Compose([
        T.RandomResizedCrop(CROP, scale=(0.5, 1.0), ratio=(0.9, 1.1)),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomRotation(15),
        T.ColorJitter(0.2, 0.2, 0.2, 0.02),
        T.ToTensor(), T.Normalize(MEAN, STD)])
    evalt = T.Compose([T.Resize(256), T.CenterCrop(CROP), T.ToTensor(), T.Normalize(MEAN, STD)])
    return train, evalt


def assign_splits(df, args):
    if args.cv_fold is not None:
        assert args.split == "case", "--cv_fold is only defined for the case-wise split"
        te, va = args.cv_fold, (args.cv_fold + 1) % CV_FOLDS
        return np.where(df.cv_fold == te, "test", np.where(df.cv_fold == va, "val", "train"))
    return df[f"split_{args.split}"].values


def stratified_fraction(d, frac, seed):
    """Seeded stratified subsample of training frames. Depends only on (seed, frac),
    NOT on arch/init, so every cell sees the same labeled subset for a given seed."""
    if frac >= 1.0:
        return d
    rng = np.random.default_rng(10_000 + seed * 100 + int(round(frac * 100)))
    keep = []
    for lab in (0, 1):
        idx = np.where(d.label.values == lab)[0]
        n = max(1, int(round(frac * len(idx))))
        keep.append(rng.choice(idx, n, replace=False))
    return d.iloc[np.sort(np.concatenate(keep))]


def smoke_subset(d, n, seed):
    rng = np.random.default_rng(seed)
    pos = np.where(d.label.values == 1)[0]
    neg = np.where(d.label.values == 0)[0]
    npos = min(len(pos), max(2, n // 10))
    idx = np.concatenate([rng.choice(pos, npos, replace=False),
                          rng.choice(neg, min(len(neg), n - npos), replace=False)])
    return d.iloc[np.sort(idx)]


# ------------------------------------------------------------------ model
def build_model(arch, init):
    name = ARCHS.get(arch, arch)
    model = timm.create_model(name, pretrained=(init == "imagenet"), num_classes=2)
    if init not in ("imagenet", "scratch"):
        load_backbone(model, init)
    return model


def load_backbone(model, path):
    sd = torch.load(path, map_location="cpu")
    for k in ("backbone", "state_dict", "model"):
        if isinstance(sd, dict) and isinstance(sd.get(k), dict):
            sd = sd[k]
            break
    clean = {}
    for k, v in sd.items():
        for pre in ("module.", "backbone.", "encoder."):
            if k.startswith(pre):
                k = k[len(pre):]
        clean[k] = v
    own = model.state_dict()
    ok = {k: v for k, v in clean.items() if k in own and own[k].shape == v.shape}
    frac = len(ok) / len(own)
    print(f"SSL init: matched {len(ok)}/{len(own)} tensors ({frac:.0%}); "
          f"head and any mismatched keys stay randomly initialised")
    if frac < 0.5:
        raise RuntimeError("Fewer than half the tensors matched: checkpoint key names or "
                           "architecture don't fit. Check how the SSL checkpoint was saved.")
    model.load_state_dict(ok, strict=False)


# ------------------------------------------------------------------ metrics
def compute_metrics(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    rec = recall_score(y, pred, labels=[0, 1], average=None, zero_division=0)
    both = len(np.unique(y)) == 2
    return {
        "threshold": float(thr),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "recall_no_lesion": float(rec[0]),
        "recall_lesion": float(rec[1]),
        "precision_lesion": float(precision_score(y, pred, pos_label=1, zero_division=0)),
        "accuracy": float((pred == y).mean()),
        "pr_auc": float(average_precision_score(y, p)) if y.sum() > 0 else float("nan"),
        "roc_auc": float(roc_auc_score(y, p)) if both else float("nan"),
        "confusion_matrix_[[tn,fp],[fn,tp]]": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
        "n": int(len(y)), "n_lesion": int(y.sum()),
    }


def best_threshold(y, p):
    grid = np.linspace(0.05, 0.95, 91)
    scores = [f1_score(y, (p >= t).astype(int), average="macro", zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


@torch.no_grad()
def predict(model, dl, device, use_amp):
    model.eval()
    out = []
    for x, _ in dl:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(x)
        out.append(torch.softmax(logits.float(), 1)[:, 1].cpu())
    return torch.cat(out).numpy()


def worker_init(worker_id):
    """Top-level (picklable) so DataLoader workers start on Windows."""
    np.random.seed(torch.initial_seed() % 2**32)


# ------------------------------------------------------------------ main
def main():
    args = get_args()
    seed_everything(args.seed)

    init_tag = args.tag or (args.init if args.init in ("imagenet", "scratch") else "ssl")
    split_tag = f"cv{args.cv_fold}" if args.cv_fold is not None else args.split
    run_name = (f"{args.arch}__{init_tag}__{split_tag}__frac{int(round(args.label_frac * 100))}"
                f"__seed{args.seed}")
    if args.majority_baseline:
        run_name = f"majority__{split_tag}"
    if args.smoke:
        run_name = "smoke_" + run_name
    run_dir = Path(args.runs_dir) / run_name
    if (Path("/content/drive/MyDrive").exists() and not args.allow_local
            and not str(Path(args.runs_dir).resolve()).startswith("/content/drive")):
        raise SystemExit(f"STOP: {Path(args.runs_dir).resolve()} is NOT on Google Drive, so results "
                         "would be lost when the session ends. Link it first: "
                         "ln -sfn /content/drive/MyDrive/endo_results/runs /content/repo/runs "
                         "(or pass --allow_local).")
    if (run_dir / "metrics.json").exists() and not args.force:
        print(f"[skip] {run_name} already finished (use --force to rerun)")
        return
    run_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(OUT_DIR / "splits.csv")
    df["split"] = assign_splits(df, args)
    tr = df[df.split == "train"]
    if args.use_neg_keep:
        tr = tr[tr.neg_keep]
    va, te = df[df.split == "val"], df[df.split == "test"]

    # ------- trivial baseline: predict "no lesion" everywhere
    if args.majority_baseline:
        m = compute_metrics(te.label.values, np.zeros(len(te)))
        (run_dir / "metrics.json").write_text(json.dumps({"test_at_0.5": m}, indent=2))
        print(json.dumps(m, indent=2))
        return

    tr = stratified_fraction(tr, args.label_frac, args.seed)
    if args.smoke:
        tr, va, te = smoke_subset(tr, 300, 0), smoke_subset(va, 200, 0), smoke_subset(te, 200, 0)
        args.epochs = 1
    print(f"{run_name}\ntrain {len(tr)} ({int(tr.label.sum())} lesion) | "
          f"val {len(va)} ({int(va.label.sum())}) | test {len(te)} ({int(te.label.sum())})")

    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"device: {device}  amp: {use_amp}")

    t_train, t_eval = make_transforms()
    g = torch.Generator().manual_seed(args.seed)
    kw = dict(num_workers=args.workers, pin_memory=device.type == "cuda",
              persistent_workers=args.workers > 0)
    dl_tr = DataLoader(FrameDS(tr, t_train), args.batch_size, shuffle=True, drop_last=True,
                       generator=g, worker_init_fn=worker_init, **kw)
    dl_va = DataLoader(FrameDS(va, t_eval), args.batch_size * 2, **kw)
    dl_te = DataLoader(FrameDS(te, t_eval), args.batch_size * 2, **kw)

    model = build_model(args.arch, args.init).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params: {n_params / 1e6:.2f}M")

    counts = np.bincount(tr.label.values, minlength=2).astype(float)
    w = (len(tr) / (2 * counts)) ** args.class_weight_power
    crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=device))
    print(f"class weights: {np.round(w, 2).tolist()}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(dl_tr) / args.accum)
    total, warm = args.epochs * steps_per_epoch, steps_per_epoch  # 1 epoch warmup
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else
        0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best = {"ap": -1.0, "epoch": -1, "state": None, "val_p": None}
    hist = []
    for ep in range(args.epochs):
        model.train()
        t0, run_loss, nb = time.time(), 0.0, 0
        opt.zero_grad(set_to_none=True)
        for i, (x, y) in enumerate(dl_tr):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(x)
            loss = crit(logits.float(), y)
            scaler.scale(loss / args.accum).backward()
            if (i + 1) % args.accum == 0 or (i + 1) == len(dl_tr):
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
            run_loss += loss.item()
            nb += 1

        vp = predict(model, dl_va, device, use_amp)
        vm = compute_metrics(va.label.values, vp)
        # select the epoch on val PR-AUC (threshold-free, steadier than val macro-F1)
        score = vm["pr_auc"] if not math.isnan(vm["pr_auc"]) else vm["macro_f1"]
        hist.append({"epoch": ep, "train_loss": run_loss / max(1, nb), "val_pr_auc": vm["pr_auc"],
                     "val_macro_f1": vm["macro_f1"], "val_recall_lesion": vm["recall_lesion"]})
        print(f"ep {ep + 1:02d}/{args.epochs} loss {run_loss / max(1, nb):.4f} | "
              f"val PR-AUC {vm['pr_auc']:.3f} macroF1 {vm['macro_f1']:.3f} "
              f"lesion recall {vm['recall_lesion']:.3f} | {time.time() - t0:.0f}s")
        if score > best["ap"]:
            best.update(ap=score, epoch=ep, val_p=vp,
                        state=copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()}))

    # ------- final evaluation with the best-epoch weights
    model.load_state_dict(best["state"])
    tp = predict(model, dl_te, device, use_amp)
    thr = best_threshold(va.label.values, best["val_p"])
    metrics = {
        "best_epoch": best["epoch"] + 1,
        "val_at_0.5": compute_metrics(va.label.values, best["val_p"]),
        "test_at_0.5": compute_metrics(te.label.values, tp),            # PRIMARY
        "test_at_val_tuned_thr": compute_metrics(te.label.values, tp, thr),  # secondary
        "val_tuned_threshold": thr,
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (run_dir / "config.json").write_text(json.dumps(
        {**vars(args), "run_name": run_name, "n_params": n_params,
         "n_train": len(tr), "n_val": len(va), "n_test": len(te)}, indent=2))
    pd.DataFrame(hist).to_csv(run_dir / "history.csv", index=False)
    va.assign(p_lesion=best["val_p"])[["uid", "case_id", "label", "p_lesion"]].to_csv(
        run_dir / "val_preds.csv", index=False)
    te.assign(p_lesion=tp)[["uid", "case_id", "label", "p_lesion"]].to_csv(
        run_dir / "test_preds.csv", index=False)
    if args.save_ckpt:
        torch.save(best["state"], run_dir / "best.pt")

    m = metrics["test_at_0.5"]
    print(f"\nTEST (thr 0.5): macro-F1 {m['macro_f1']:.3f} | lesion recall {m['recall_lesion']:.3f} | "
          f"PR-AUC {m['pr_auc']:.3f} | acc {m['accuracy']:.3f}")
    print(f"saved -> {run_dir}")


if __name__ == "__main__":
    main()
