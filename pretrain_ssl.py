"""Domain-specific self-supervised pretraining on the unlabeled pool (data/ssl_pool.csv).

  resnet18  -> MoCo v2-style contrastive learning (momentum encoder + queue)
  deit_tiny -> DINO-style self-distillation (student/teacher, multi-crop, centering)

By default both START FROM ImageNet weights and continue pretraining on laparoscopic
frames ("continued pretraining"). That is far stronger than SSL from scratch on ~50k
frames, but say so explicitly in your methods. Use --init scratch for the from-scratch
variant.

Examples
--------
python pretrain_ssl.py --arch resnet18  --epochs 30 --max_images 25000
python pretrain_ssl.py --arch deit_tiny --epochs 30 --max_images 25000
python pretrain_ssl.py --arch resnet18 --smoke --init scratch     # quick code check

Output: ckpt/ssl_<arch>.pt  = {"backbone": state_dict, "meta": {...}}
        -> use with:  python train.py --arch <arch> --init ckpt/ssl_<arch>.pt
Progress is saved every epoch to ckpt/ssl_<arch>_resume.pt and picked up
automatically if the run is restarted (Colab disconnects), unless --fresh is given.

Design notes
- MoCo: the key encoder runs with BatchNorm in eval mode (running stats copied from the
  query encoder each step). This avoids the BN "information leak" that shuffle-BN solves
  on multi-GPU, with no extra machinery on one GPU.
- Colour augmentation is deliberately weaker than the ImageNet defaults: lesion colour
  (red/blue/black) is diagnostic, so it should not be augmented away.
- No labels are read. The pool excludes val/test surgeries (see 04_make_splits.py).
"""
import argparse
import copy
import math
import random
import time
from itertools import chain
from pathlib import Path

import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from common import OUT_DIR
from train import ARCHS, MEAN, STD, seed_everything


# ------------------------------------------------------------------ data
class GaussianBlur:
    def __init__(self, p, sigma=(0.1, 2.0)):
        self.p, self.sigma = p, sigma

    def __call__(self, img):
        if random.random() < self.p:
            return img.filter(ImageFilter.GaussianBlur(random.uniform(*self.sigma)))
        return img


def make_aug(size, scale, blur_p):
    return T.Compose([
        T.RandomResizedCrop(size, scale=scale, ratio=(0.75, 1.333)),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomApply([T.ColorJitter(0.3, 0.3, 0.2, 0.03)], p=0.8),   # weak: colour matters
        T.RandomGrayscale(0.05),
        GaussianBlur(blur_p),
        T.ToTensor(), T.Normalize(MEAN, STD)])


class SSLDataset(Dataset):
    def __init__(self, paths, views):
        self.paths, self.views = paths, views

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            im = im.convert("RGB")
        return [t(im) for t in self.views]


# ------------------------------------------------------------------ models
def make_backbone(arch, init):
    kw = {"dynamic_img_size": True} if arch.startswith("deit") else {}  # small local crops
    return timm.create_model(ARCHS.get(arch, arch), pretrained=(init == "imagenet"),
                             num_classes=0, **kw)


class MoCo(nn.Module):
    def __init__(self, arch, init, batch_size, dim=128, K=4096, m=0.99, T=0.2):
        super().__init__()
        self.m, self.T = m, T
        self.q_bb = make_backbone(arch, init)
        feat = self.q_bb.num_features
        self.q_head = nn.Sequential(nn.Linear(feat, 512), nn.ReLU(inplace=True),
                                    nn.Linear(512, dim))
        self.k_bb, self.k_head = copy.deepcopy(self.q_bb), copy.deepcopy(self.q_head)
        for p in chain(self.k_bb.parameters(), self.k_head.parameters()):
            p.requires_grad = False
        K = max(batch_size, (K // batch_size) * batch_size)  # queue length multiple of batch
        self.K = K
        self.register_buffer("queue", F.normalize(torch.randn(dim, K), dim=0))
        self.register_buffer("ptr", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def _momentum_update(self):
        for q, k in zip(chain(self.q_bb.parameters(), self.q_head.parameters()),
                        chain(self.k_bb.parameters(), self.k_head.parameters())):
            k.mul_(self.m).add_(q.detach(), alpha=1 - self.m)
        for q, k in zip(self.q_bb.buffers(), self.k_bb.buffers()):  # BN running stats
            k.copy_(q)

    @torch.no_grad()
    def _enqueue(self, k):
        n, ptr = k.shape[0], int(self.ptr)
        self.queue[:, ptr:ptr + n] = k.T
        self.ptr[0] = (ptr + n) % self.K

    def forward(self, views, it, total, ep):
        im_q, im_k = views
        q = F.normalize(self.q_head(self.q_bb(im_q)).float(), dim=1)
        with torch.no_grad():
            self._momentum_update()
            self.k_bb.eval()
            self.k_head.eval()
            k = F.normalize(self.k_head(self.k_bb(im_k)).float(), dim=1)
        l_pos = (q * k).sum(1, keepdim=True)
        l_neg = q @ self.queue.clone().detach()
        logits = torch.cat([l_pos, l_neg], 1) / self.T
        loss = F.cross_entropy(logits, torch.zeros(len(q), dtype=torch.long, device=q.device))
        self._enqueue(k)
        return loss

    def after_step(self, it, total):
        pass

    def cancel_last_layer_grads(self, ep):
        pass

    def export_state(self):
        return self.q_bb.state_dict()


class DINOHead(nn.Module):
    def __init__(self, in_dim, out_dim=4096, hidden=1024, bottleneck=256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, bottleneck))
        self.last = nn.Parameter(torch.randn(out_dim, bottleneck) * 0.02)

    def forward(self, x):
        x = F.normalize(self.mlp(x), dim=-1)
        return x @ F.normalize(self.last, dim=-1).t()   # cosine similarity to prototypes


class DINO(nn.Module):
    def __init__(self, arch, init, out_dim=4096, t_temp=0.04, s_temp=0.1, base_m=0.996):
        super().__init__()
        self.t_temp, self.s_temp, self.base_m = t_temp, s_temp, base_m
        self.s_bb = make_backbone(arch, init)
        self.s_head = DINOHead(self.s_bb.num_features, out_dim)
        self.t_bb, self.t_head = copy.deepcopy(self.s_bb), copy.deepcopy(self.s_head)
        for p in chain(self.t_bb.parameters(), self.t_head.parameters()):
            p.requires_grad = False
        self.register_buffer("center", torch.zeros(1, out_dim))

    def forward(self, views, it, total, ep):
        g, loc = views[:2], views[2:]
        with torch.no_grad():
            t = self.t_head(self.t_bb(torch.cat(g))).float()
        t_chunks = t.chunk(2)
        s_chunks = list(self.s_head(self.s_bb(torch.cat(g))).float().chunk(2))
        if loc:
            s_chunks += list(self.s_head(self.s_bb(torch.cat(loc))).float().chunk(len(loc)))

        t_probs = [F.softmax((x - self.center) / self.t_temp, dim=-1).detach() for x in t_chunks]
        s_logp = [F.log_softmax(x / self.s_temp, dim=-1) for x in s_chunks]
        total_loss, n = 0.0, 0
        for iq, tp in enumerate(t_probs):
            for v, sl in enumerate(s_logp):
                if v == iq:
                    continue
                total_loss = total_loss + (-tp * sl).sum(-1).mean()
                n += 1
        with torch.no_grad():
            self.center.mul_(0.9).add_(0.1 * t.mean(0, keepdim=True))
        return total_loss / n

    @torch.no_grad()
    def after_step(self, it, total):
        m = 1 - (1 - self.base_m) * (math.cos(math.pi * it / total) + 1) / 2
        for s, t in zip(chain(self.s_bb.parameters(), self.s_head.parameters()),
                        chain(self.t_bb.parameters(), self.t_head.parameters())):
            t.mul_(m).add_(s.detach(), alpha=1 - m)

    def cancel_last_layer_grads(self, ep):
        if ep < 1:                       # DINO trick: freeze prototypes in epoch 1
            self.s_head.last.grad = None

    def export_state(self):
        return self.t_bb.state_dict()    # teacher backbone is the one to use


# ------------------------------------------------------------------ main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", default="resnet18", choices=["resnet18", "deit_tiny"])
    p.add_argument("--method", default=None, choices=["moco", "dino"],
                   help="default: moco for resnet18, dino for deit_tiny")
    p.add_argument("--init", default="imagenet", choices=["imagenet", "scratch"])
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--local_crops", type=int, default=4, help="DINO only")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max_images", type=int, default=0, help="subsample the pool (0 = all)")
    p.add_argument("--ckpt_dir", default="ckpt")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fresh", action="store_true", help="ignore any resume checkpoint")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--allow_local", action="store_true",
                   help="skip the check that outputs go to Google Drive on Colab")
    args = p.parse_args()
    default_method = "moco" if args.arch == "resnet18" else "dino"
    method = args.method or default_method
    # non-default method gets its own filenames so it never overwrites/resumes another run
    suffix = "" if method == default_method else f"_{method}"
    if args.smoke:
        args.epochs, args.batch_size, args.max_images, args.workers = 1, 16, 64, 0
        args.local_crops = min(args.local_crops, 2)
    seed_everything(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    if device.type == "cpu":
        print("WARNING: no GPU found; SSL pretraining on CPU will be extremely slow.")

    pool = pd.read_csv(OUT_DIR / "ssl_pool.csv")
    if args.max_images and len(pool) > args.max_images:
        pool = pool.sample(args.max_images, random_state=args.seed)
    paths = [str(OUT_DIR / x) for x in pool.path]
    print(f"{args.arch} / {method} / init={args.init} | {len(paths)} unlabeled frames | "
          f"{args.epochs} epochs | batch {args.batch_size} | device {device}")

    if method == "moco":
        views = [make_aug(224, (0.2, 1.0), 0.5), make_aug(224, (0.2, 1.0), 0.5)]
        model = MoCo(args.arch, args.init, args.batch_size)
        lr = args.lr or 0.015                       # SGD; lowered for continued pretraining
        params = [q for q in model.parameters() if q.requires_grad]
        opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=1e-4)
    else:
        views = [make_aug(224, (0.4, 1.0), 1.0), make_aug(224, (0.4, 1.0), 0.1)] + \
                [make_aug(96, (0.05, 0.4), 0.5) for _ in range(args.local_crops)]
        model = DINO(args.arch, args.init)
        lr = args.lr or 1e-4                        # AdamW; lowered for continued pretraining
        params = [q for q in model.parameters() if q.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.04)
    model.to(device)

    dl = DataLoader(SSLDataset(paths, views), args.batch_size, shuffle=True, drop_last=True,
                    num_workers=args.workers, pin_memory=device.type == "cuda",
                    persistent_workers=args.workers > 0)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    steps = len(dl)
    total = args.epochs * steps
    warm = steps

    ckpt_dir = Path(args.ckpt_dir)
    if (Path("/content/drive/MyDrive").exists() and not args.allow_local
            and not str(ckpt_dir.resolve()).startswith("/content/drive")):
        raise SystemExit(f"STOP: {ckpt_dir.resolve()} is NOT on Google Drive, so checkpoints would be "
                         "lost when the session ends. Link it first: "
                         "ln -sfn /content/drive/MyDrive/endo_results/ckpt /content/repo/ckpt "
                         "(or pass --allow_local).")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_path = ckpt_dir / f"ssl_{args.arch}{suffix}.pt"
    resume_path = ckpt_dir / f"ssl_{args.arch}{suffix}_resume.pt"
    start_ep = 0
    if resume_path.exists() and not args.fresh and not args.smoke:
        st = torch.load(resume_path, map_location="cpu")
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        scaler.load_state_dict(st["scaler"])
        start_ep = st["epoch"]
        print(f"Resuming from epoch {start_ep}")

    for ep in range(start_ep, args.epochs):
        model.train()
        t0, run, nb = time.time(), 0.0, 0
        for i, batch in enumerate(dl):
            it = ep * steps + i
            cur = lr * ((it + 1) / warm if it < warm else
                        0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (it - warm) / max(1, total - warm))))
            for gp in opt.param_groups:
                gp["lr"] = cur
            batch = [v.to(device, non_blocking=True) for v in batch]
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = model(batch, it, total, ep)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(params, 3.0)
            model.cancel_last_layer_grads(ep)
            scaler.step(opt)
            scaler.update()
            model.after_step(it, total)
            run += loss.item()
            nb += 1
            if not math.isfinite(run):
                raise RuntimeError("Loss became NaN/inf: lower --lr and rerun with --fresh.")
        print(f"epoch {ep + 1:02d}/{args.epochs} loss {run / max(1, nb):.4f} "
              f"lr {cur:.2e} | {time.time() - t0:.0f}s")
        if not args.smoke:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "scaler": scaler.state_dict(), "epoch": ep + 1}, resume_path)

    meta = {"arch": args.arch, "method": method, "init": args.init,
            "epochs": int(args.epochs), "n_images": int(len(paths)), "seed": int(args.seed)}
    torch.save({"backbone": {k: v.detach().cpu() for k, v in model.export_state().items()},
                "meta": meta}, out_path)
    print(f"saved backbone -> {out_path}")


if __name__ == "__main__":
    main()
