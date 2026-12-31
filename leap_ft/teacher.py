"""A DINOv2 teacher: a pretrained ViT (dinov2_vits14 by default) with a small heatmap head,
fine-tuned on the same supervision as LEAP (hand labels, synthetic crops, the automatic
pupil labels), to make pseudo-labels for LEAP.

A later round: with --pupil-files the pupil comes from earlier teachers where they agree, not
from EllSeg-Gen, which lashes mislead (train.agreed_pupils). With --glasses a share of the
views is seen through glasses (leap_ft.glasses); of the real frames only those also get an
earlier teacher's outline (--worn-file), read from the clear picture. Clear views learn their
outline from the hand labels and the synthetic crops alone, so an earlier teacher's habits are
not handed down there. --extra adds recordings: their pupils and hand labels, not the earlier
teacher's outline.

Why a different family: a LEAP fine-tune as a teacher shares LEAP's biases. A ViT pretrained
on web images by self-supervision fails differently, and its features carry correspondences
well.

Model: the 224 crop as three equal channels (ImageNet normalization) -> ViT-S/14 patch
tokens (16 x 16 x 384) -> conv, 2x up, conv, 2x up -> 7 heatmaps 64 x 64 -> soft-argmax
(the expected position under a softmax): points in 0..1, LEAP's [B, 14] layout, so
train.loss_fn applies as it is.

Margin (--margin 28; checkpoints without one keep 0): the teacher looks at the crop and 28 px
(two patches) more on every side, and its heatmaps cover that whole area, so it can place a
point outside the crop: a soft-argmax over the crop alone cannot, and with --aug wide a fifth
of the p0 targets lie outside. The margin shows what the camera frame has there. Where only
the crop is known it is filled with the crop's mean, which training does to half of its
images. Points further out than the margin are not trained on.

Weights: torch.hub, facebookresearch/dinov2 (Apache 2.0), cached under models/torch_hub
(not in the repo).

Usage: python -m leap_ft.teacher --name NAME --synth SET [--steps N] [--norm-lids] [--along W] ...
       python -m leap_ft.teacher pseudo NAME [--device dml]   (pseudo-labels for train --pseudo-file)
"""

import argparse
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from leap_ft import train as T
from leap_ft.base import REPO
from leap_ft.build_dataset import DATA, splits
from leap_ft.recording import crop_affine, recrop

HUB = REPO / "models" / "torch_hub"
SHIFT = (9.0, 5.0)  # px, the pseudo-label votes' shift (not a multiple of the 14 px patch)
MARGIN = 28  # px, whole patches
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def backbone(arch):
    os.environ.setdefault("TORCH_HOME", str(HUB))
    repo = HUB / "hub" / "facebookresearch_dinov2_main"
    return torch.hub.load(str(repo), arch, source="local", pretrained=True)


class Up2(nn.Module):
    """2x bilinear upsampling (align_corners=False), written out: torch-directml's
    nn.Upsample gets it wrong (points about 5 px up and left).
    The same numbers as nn.Upsample(scale_factor=2, mode="bilinear") elsewhere, and no
    weights, so checkpoints trained with either load into the other."""

    @staticmethod
    def axis(x, dim):
        n = x.size(dim)
        prev = torch.cat([x.narrow(dim, 0, 1), x.narrow(dim, 0, n - 1)], dim)
        nxt = torch.cat([x.narrow(dim, 1, n - 1), x.narrow(dim, n - 1, 1)], dim)
        return torch.stack([0.75 * x + 0.25 * prev, 0.75 * x + 0.25 * nxt], dim + 1).flatten(dim, dim + 1)

    def forward(self, x):
        return self.axis(self.axis(x, 2), 3)


class Teacher(nn.Module):
    def __init__(self, arch="dinov2_vits14", pretrained=True, margin=0):
        super().__init__()
        self.margin = margin / T.CROP
        self.vit = backbone(arch) if pretrained else torch.hub.load(str(HUB / "hub" / "facebookresearch_dinov2_main"), arch, source="local", pretrained=False)
        d = self.vit.embed_dim
        self.head = nn.Sequential(
            nn.Conv2d(d, 256, 3, padding=1), nn.BatchNorm2d(256), nn.GELU(),
            Up2(),
            nn.Conv2d(256, 128, 3, padding=1), nn.BatchNorm2d(128), nn.GELU(),
            Up2(),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.GELU(),
            nn.Conv2d(128, 7, 1),
        )

    def forward(self, x):
        """x: [B, 1, S, S] in 0..1, S the crop's 224 and the margin on both sides -> [B, 14]
        points in 0..1 of the crop."""
        x = (x.expand(-1, 3, -1, -1) - MEAN.to(x)) / STD.to(x)
        tok = self.vit.forward_features(x)["x_norm_patchtokens"]
        b, n, d = tok.shape
        s = int(round(math.sqrt(n)))
        h = self.head(tok.transpose(1, 2).reshape(b, d, s, s)).float()
        hb, k, H, W = h.shape
        p = torch.softmax(h.reshape(hb, k, -1), -1).reshape(hb, k, H, W)
        xs = (torch.arange(W, device=h.device, dtype=torch.float32) + 0.5) / W
        ys = (torch.arange(H, device=h.device, dtype=torch.float32) + 0.5) / H
        q = torch.stack([(p.sum(2) * xs).sum(-1), (p.sum(3) * ys).sum(-1)], -1).reshape(hb, 14)
        return q * (1 + 2 * self.margin) - self.margin


def blank_margin(x, m):
    """x [..., S, S] with its margin of m px filled with the crop's mean."""
    crop = x[..., m:-m, m:-m]
    y = np.empty_like(x)
    y[:] = crop.mean((-2, -1), keepdims=True)
    y[..., m:-m, m:-m] = crop
    return y


class TeacherModel:
    """Callable: [N, 224, 224] uint8 -> [N, 7, 2] in 0..1. A teacher
    with a margin also takes the crops with it (recording.recrop's pad)."""

    def __init__(self, path, dev):
        ck = torch.load(path, weights_only=True)
        self.margin = ck.get("margin", 0)
        self.m = Teacher(ck["arch"], pretrained=False, margin=self.margin)
        self.m.load_state_dict(ck["state"])
        self.m = self.m.eval().to(dev)
        self.dev = dev

    @torch.no_grad()
    def __call__(self, crops, chunk=None):
        # DirectML: 64 images at once can hang the driver, 8 work.
        chunk = chunk or (64 if torch.device(self.dev).type in ("cuda", "cpu") else 8)
        out = []
        for i in range(0, len(crops), chunk):
            x = np.asarray(crops[i : i + chunk], np.float32)[:, None] / 255
            if self.margin and x.shape[-1] == T.CROP:
                x = blank_margin(np.pad(x, ((0, 0), (0, 0), (self.margin,) * 2, (self.margin,) * 2)), self.margin)
            x = torch.from_numpy(x).to(self.dev)
            out.append(self.m(x).cpu())
        return torch.cat(out).reshape(-1, 7, 2).numpy().astype(np.float32)


def views(crops, points, weight, idx, rng, frames=None, affines=None, margin=0, glasses=0.0, worn_weight=None):
    """crops: with the margin where there are no frames (the synthetic set's wide.npy). glasses: the
    share of the views seen through glasses; worn_weight: the points' weights in those."""
    xs, ps, ws = [], [], []
    for i in idx:
        src = {} if frames is None else {"frame": frames[i], "to_frame": affines[i]}
        worn = glasses > 0 and rng.random() < glasses
        w = (worn_weight if worn and worn_weight is not None else weight)[i]
        x, p, w = T.augment(crops[i], points[i], w, rng, pad=margin, worn=worn, **src)
        if margin:
            if rng.random() < 0.5:
                x = blank_margin(x, margin)
            far = ((p < -margin / T.CROP) | (p > 1 + margin / T.CROP)).any(-1)
            w = np.where(far, 0, w).astype(np.float32)
        xs.append(x)
        ps.append(p)
        ws.append(w)
    return torch.from_numpy(np.stack(xs)[:, None] / np.float32(255)), torch.from_numpy(np.stack(ps).astype(np.float32)), torch.from_numpy(np.stack(ws))


def worn_weights(weight, hand_idx, good):
    """(weights without glasses, weights with) from T.load's, in which an earlier teacher's
    outline counts everywhere: only with glasses, and only on the good frames, where that
    teacher is right (open eyes: it holds a closing one half open; and pictures that were
    clear). Hand labels count in both."""
    auto = np.ones(len(weight), bool)
    auto[hand_idx] = False
    clear, worn = weight.copy(), weight.copy()
    clear[auto, :6] = 0
    worn[auto & ~good, :6] = 0
    return clear, worn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--arch", default="dinov2_vits14")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--hand-per-batch", type=int, default=8)
    ap.add_argument("--synth", required=True, help="synthetic dataset data/SYNTH, see README")
    ap.add_argument("--synth-share", type=float, default=0.4, help="share of the batch after the hand frames")
    ap.add_argument("--synth-weights", default="1,0.4,0.4,1,0.4,0.4,1")
    ap.add_argument("--auto-weights", default="0,0,0,0,0,0,1")
    ap.add_argument("--lr", type=float, default=5e-4, help="head")
    ap.add_argument("--lr-backbone", type=float, default=2e-5)
    ap.add_argument("--norm-lids", action="store_true")
    ap.add_argument("--norm-shoulders", action="store_true", help="with --norm-lids, p1 p5 to the lidnorm shoulders too")
    ap.add_argument("--along", type=float, default=1.0)
    ap.add_argument("--aug", default="wide", choices=["normal", "wide", "xwide"])
    ap.add_argument("--freeze-steps", type=int, default=0, help="train the head alone this many steps first (LP-FT), then the backbone too, its warm-up starting there")
    ap.add_argument("--synth-first-steps", type=int, default=0, help="this many steps first with --synth-first-share synthetic (after the hand frames), then --synth-share")
    ap.add_argument("--synth-first-share", type=float, default=0.9)
    ap.add_argument("--stage2-lr", type=float, default=1.0, help="learning-rate factor (both groups) after --synth-first-steps")
    ap.add_argument("--margin", type=int, default=MARGIN, choices=[0, 14, 28, 42], help="px around the crop the teacher also sees and may place points in")
    ap.add_argument("--extra", default="", help="comma-separated recordings to train on besides the splits' ones; no longer a test after that")
    ap.add_argument("--pupil-files", default="", help="comma-separated pseudo-label file stems of earlier teachers: the pupil from them where they agree instead of EllSeg-Gen's (train.agreed_pupils)")
    ap.add_argument("--glasses", type=float, default=0.0, help="share of the views seen through glasses (leap_ft.glasses)")
    ap.add_argument("--worn-file", default="", help="with --glasses: pseudo-label file stem of an earlier teacher, the outline of the real frames' views with glasses")
    ap.add_argument("--worn-weight", type=float, default=0.5, help="weight of those outlines")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--smoke", action="store_true", help="CPU, tiny: check the code runs")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    out_dir = REPO / "runs" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    s = splits()
    names = s["train"] + T.extra_names(args.extra, s)
    pupil_files = [f for f in args.pupil_files.split(",") if f]
    worn = {"pseudo": (args.worn_weight, 3.0, 3.0, list(range(6))), "pseudo_file": args.worn_file} if args.worn_file else {}
    crops, points, weight = T.load(names, hand=True, auto_weights=[float(v) for v in args.auto_weights.split(",")], pupil_files=pupil_files, **worn)
    hand_idx = T.hand_frames(names)
    worn_weight = None
    if worn:
        clear = [T.open_frames(np.load(DATA / n / f"{args.worn_file}.npz")["points"]) & (n in s["train"]) for n in names]
        weight, worn_weight = worn_weights(weight, hand_idx, np.concatenate(clear))
        print(f"--worn-file: an outline with glasses on {int((worn_weight[:, :6].sum(1) > weight[:, :6].sum(1)).sum())} real frames", flush=True)
    if pupil_files:
        print(f"--pupil-files: a pupil on {int((weight[:, 6] > 0).sum())} of {len(weight)} frames", flush=True)
    hand_idx = hand_idx[weight[hand_idx].sum(1) > 0]
    if args.norm_lids:
        from leap_ft import lidnorm

        print("--norm-lids:", lidnorm.normalize_set(points, weight, hand_idx, shoulders=args.norm_shoulders), "hand frames", flush=True)
    T.ALONG = args.along
    if args.aug == "wide":
        T.AUG.update(T.AUG_WIDE)
    elif args.aug == "xwide":
        T.AUG.update(T.AUG_XWIDE)
    use = np.nonzero(weight.sum(1) > 0)[0]
    frames = np.concatenate([np.load(DATA / n / "frames.npy") for n in names])
    affines = np.concatenate(
        [np.repeat(crop_affine(json.loads((DATA / n / "meta.json").read_text(encoding="utf-8"))["crop"])[None], len(np.load(DATA / n / "times.npy")), 0) for n in names]
    )
    sw = np.load(DATA / args.synth / "weights.npy") * np.asarray([float(v) for v in args.synth_weights.split(",")], np.float32)
    if args.margin and args.margin != MARGIN:
        raise SystemExit(f"the synthetic wide.npy has a margin of {MARGIN} px: --margin 0 or {MARGIN}")
    synth = (np.load(DATA / args.synth / ("wide.npy" if args.margin else "crops.npy")), np.load(DATA / args.synth / "points.npy").astype(np.float64), sw.astype(np.float32))
    n_hand = args.hand_per_batch

    def mix(k):
        """(real, hand, synthetic) frames in step k's batch."""
        if args.smoke:
            return 2, 1, 1
        share = args.synth_first_share if k < args.synth_first_steps else args.synth_share
        n_syn = int(round((args.batch - n_hand) * share))
        return args.batch - n_hand - n_syn, n_hand, n_syn

    print(f"{len(use)} real frames ({len(hand_idx)} hand), {len(synth[0])} synthetic; batch (real, hand, synthetic) {mix(0)}, from step {args.synth_first_steps}: {mix(args.synth_first_steps)}", flush=True)

    dev = torch.device("cpu" if args.smoke else args.device)
    model = Teacher(args.arch, margin=args.margin).to(dev)
    steps = 3 if args.smoke else args.steps
    params = [{"params": model.vit.parameters(), "lr": args.lr_backbone}, {"params": model.head.parameters(), "lr": args.lr}]
    opt = torch.optim.AdamW(params, weight_decay=1e-4, fused=dev.type == "cuda")

    def cosine(k, begin):
        """Warm-up then cosine to 0 at the last step, starting at step `begin` (0 before)."""
        if k < begin:
            return 0.0
        n = max(1, steps - begin)
        warm = max(1, n // 20)
        j = k - begin
        f = (j + 1) / warm if j < warm else 0.5 * (1 + math.cos(math.pi * (j - warm) / max(1, n - warm)))
        return f * (args.stage2_lr if k >= args.synth_first_steps > 0 else 1.0)

    sched = torch.optim.lr_scheduler.LambdaLR(opt, [lambda k: cosine(k, args.freeze_steps), lambda k: cosine(k, 0)])
    # LP-FT: the backbone has no gradient at all while frozen, so AdamW keeps no moments
    # from the random head's first, large gradients.
    for q in model.vit.parameters():
        q.requires_grad_(args.freeze_steps <= 0)
    amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    def prepare(seed, k):
        r = np.random.default_rng(seed)
        n_real, n_hand, n_syn = mix(k)
        a = views(crops, points, weight, r.choice(use, n_real), r, frames, affines, args.margin, args.glasses, worn_weight)
        b = views(crops, points, weight, r.choice(hand_idx, n_hand, replace=False), r, frames, affines, args.margin, args.glasses)
        if not n_syn:
            return tuple(torch.cat(v) for v in zip(a, b))
        c = views(*synth, r.choice(len(synth[0]), n_syn, replace=False), r, margin=args.margin, glasses=args.glasses)
        return tuple(torch.cat(v) for v in zip(a, b, c))

    seeds = rng.integers(0, 2**63, steps)
    pool = ThreadPoolExecutor(4)
    ahead = [pool.submit(prepare, seeds[j], j) for j in range(min(4, steps))]
    start, run_loss, log = time.time(), 0.0, []
    model.train()
    for k in range(steps):
        x, p, w = ahead.pop(0).result()
        if k + 4 < steps:
            ahead.append(pool.submit(prepare, seeds[k + 4], k + 4))
        if k == args.freeze_steps > 0:
            for q in model.vit.parameters():
                q.requires_grad_(True)
            print("backbone unfrozen at step", k, flush=True)
        x, p, w = x.to(dev), p.to(dev), w.to(dev)
        opt.zero_grad()
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            out = model(x)
        loss = T.loss_fn(out.float(), p, w)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        run_loss += float(loss.detach())
        if (k + 1) % 200 == 0 or k + 1 == steps:
            entry = {"step": k + 1, "loss": round(run_loss / (200 if (k + 1) % 200 == 0 else (k + 1) % 200), 4), "s": round(time.time() - start)}
            print(entry, flush=True)
            log.append(entry)
            run_loss = 0.0
    pool.shutdown()
    torch.save({"arch": args.arch, "margin": args.margin, "state": {k: v.cpu() for k, v in model.state_dict().items()}}, out_dir / "teacher.pt")
    (out_dir / "log.json").write_text(json.dumps({"args": vars(args), "log": log}, indent=2) + "\n", encoding="utf-8")
    print("saved", out_dir / "teacher.pt", flush=True)
    return 0


def pseudo_main(argv):
    """Pseudo-labels (data/NAME/OUT.npz: points, spread, jump) from one teacher: the crop (cut
    from the camera frame with the teacher's margin, if it has one), its mirror image and two
    copies shifted by (+-SHIFT) px are its four votes. points: their mean, 0..1 of the crop;
    spread: the largest distance of a vote from it; jump: its distance from the +-2 frame
    median (both in 224-crop px)."""
    ap = argparse.ArgumentParser(prog="leap_ft.teacher pseudo")
    ap.add_argument("run")
    ap.add_argument("--out", default=None, help="file stem in data/NAME/ (default pseudo_RUN)")
    ap.add_argument("--device", default="cuda", choices=["cuda", "dml", "cpu"])
    ap.add_argument("names", nargs="*", help="recordings (default: the training ones)")
    a = ap.parse_args(argv)
    if a.device == "dml":
        from leap_ft.device import dml

        dev = dml()
    else:
        dev = torch.device(a.device)
    m = TeacherModel(str(REPO / "runs" / a.run / "teacher.pt"), dev)
    out = a.out or f"pseudo_{a.run}"
    for name in a.names or splits()["train"]:
        crops = np.load(DATA / name / "crops.npy")
        if m.margin:
            frames = np.load(DATA / name / "frames.npy")
            to_frame = crop_affine(json.loads((DATA / name / "meta.json").read_text(encoding="utf-8"))["crop"])
            crops = np.stack([recrop(f, to_frame, m.margin) for f in frames])
        votes = [m(crops) * 224]
        for d in (SHIFT, (-SHIFT[0], -SHIFT[1])):
            M = np.float32([[1, 0, d[0]], [0, 1, d[1]]])
            if m.margin:
                back = np.array([[1.0, 0, -d[0]], [0, 1, -d[1]], [0, 0, 1]])
                moved = np.stack([recrop(f, to_frame @ back, m.margin) for f in frames])
            else:
                moved = np.stack([cv2.warpAffine(c, M, (224, 224), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for c in crops])
            votes.append(m(moved) * 224 - np.float32(d))
        q = m(np.ascontiguousarray(crops[:, :, ::-1]))[:, T.FLIP_ORDER] * 224
        q[..., 0] = 224 - q[..., 0]
        votes = np.stack(votes + [q])
        mean = votes.mean(0)
        spread = np.linalg.norm(votes - mean, axis=-1).max(0).astype(np.float32)
        pad = np.concatenate([mean[:1].repeat(2, 0), mean, mean[-1:].repeat(2, 0)])
        med = np.median(np.stack([pad[k : k + len(mean)] for k in range(5)]), 0)
        jump = np.linalg.norm(mean - med, axis=-1).astype(np.float32)
        np.savez(DATA / name / f"{out}.npz", points=(mean / 224).astype(np.float32), spread=spread, jump=jump, teachers=np.array([f"teacher:{a.run}"]), skip=np.array([]))
        print(f"{name}: {len(crops)} frames, spread median {np.median(spread):.2f} px, jump median {np.median(jump):.2f} px", flush=True)
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(pseudo_main(sys.argv[2:]) if len(sys.argv) > 1 and sys.argv[1] == "pseudo" else main())
