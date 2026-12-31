"""Fine-tunes LEAP on the automatic labels, the hand labels, pseudo-labels and synthetic crops.

- Targets: the labels' points where their weight is above 0; nothing elsewhere. The
  outline labels are base LEAP's own smoothed points, so they also keep the lids'
  meaning (the anti-forgetting term); the pupil labels are EllSeg-Gen's, where base
  LEAP is off.
- Loss: smooth L1 in pixels of the 112 input (beta 1 px), times each point's weight.
- Augmentation on the 224 crop before the app's resize: small rotation, scale and shift
  (like crop jitter), brightness, contrast, gamma, blur, noise, and a horizontal flip
  with the point order swapped (0<->3, 1<->2, 4<->5), standing in for the right eye.
- Unsupervised terms on every training frame, labelled or not (--unsup > 0), weighted
  towards the hard frames that have no labels:
  - equivariance: two differently augmented views of a frame, their predictions mapped
    back to the frame, must agree;
  - temporal: the frame's prediction stays near the mean of its neighbours' (t-1, t+1),
    each through its own augmentation; the penalty stops growing past TEMPORAL_CAP_PX
    so blinks and saccades, which are real, don't count.
- The hand corrections (labels.corrections) are held out for scoring; with --train-on-hand those of
  the training recordings are trained on (weight corrections.REVIEWED_WEIGHT) and only
  the held-out recordings' are scored.
- Synthetic crops (--synth NAME, data/NAME/, see README) can be mixed in: a fixed
  share of every batch (--synth-share), their labels weighted per point (--synth-weights:
  the corners and pupil are the render's geometry, the lid points' places along the lid
  follow a hand-label rule, so they count less). An epoch is still one pass over the real
  frames, so a share s makes it 1 / (1 - s) times as many steps. Synthetic crops are
  moved within themselves (no camera frame), whatever --source says.
- AdamW, warm-up then cosine; the best epoch on the validation recordings is kept.
- Runs on the CPU, or on CUDA (--device cuda) in chunks of --chunk
  images with the gradients summed (cards under 6 GB); not on DirectML (see device.py).
  On CUDA, --amp fp16|bf16 runs the forward and backward passes in that half precision
  on tensor cores, channels-last (fp16: RTX 20xx and later, with a gradient scaler;
  bf16: RTX 30xx and later, fp32's range so no scaler); otherwise full fp32 (no TF32).
  Augmentation is prepared PREFETCH steps ahead in worker threads.

Writes runs/NAME/: best.pt (state_dict), log.json, leap-ft.onnx (the export of the best
epoch) and leap-ft-last.onnx (the last epoch's).
Usage: python -m leap_ft.train [--name NAME] [--epochs N] [--lr LR]
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
import math
import os
import sys
import time

import cv2
import numpy as np
import torch

from leap_ft import app, device
from leap_ft.base import REPO, SIDE, as_points, levelled, load_torch
from leap_ft.build_dataset import DATA, splits
from leap_ft.export import export
from leap_ft.glasses import glasses
from leap_ft.labels import corrections
from leap_ft.recording import crop_affine, model_input, recrop

CROP = 224
FLIP_ORDER = [3, 2, 1, 0, 5, 4, 6]
TEMPORAL_CAP_PX = 2.0
# Geometric augmentation, in 224-crop pixels and degrees; --aug wide widens it to cover
# where the eye sits after the headset is put on again (see leap_ft.robustness).
AUG = {"shift_x": 8.0, "shift_y": 8.0, "scale": (0.95, 1.05), "rot": 8.0}
AUG_WIDE = {"shift_x": 40.0, "shift_y": 20.0, "scale": (0.8, 1.25), "rot": 15.0}
# xwide: also for eyes that reach the crop's bottom edge.
AUG_XWIDE = {"shift_x": 40.0, "shift_y": 40.0, "scale": (0.8, 1.4), "rot": 15.0}
HARD_SHARE = 0.5
# --lowres: share of views shrunk to 35-75 % and scaled back up (cameras of a lower
# resolution).
LOWRES = 0.0

# --glasses: this share of the training images looks as if taken through glasses (leap_ft.glasses).
GLASSES = 0.0
# Steps prepared ahead: one step's augmentation can be slower than an fp16 step, so one
# thread would leave the GPU waiting.
PREFETCH = 3


def patient(make, *args, tries=30, wait=10):
    """make(*args), again after a pause when Windows has no memory left to give: other
    programs' use of it comes and goes."""
    for left in range(tries - 1, -1, -1):
        try:
            return make(*args)
        except MemoryError:
            if not left:
                raise
            print(f"out of system memory, trying again in {wait} s", flush=True)
            time.sleep(wait)


def save_state(path, epoch, best, log, rng, ema, **parts):
    """Everything the next epoch needs, for --resume; replaced in one move."""
    state = {"epoch": epoch, "best": best, "log": log, "rng": rng.bit_generator.state, "ema": ema}
    torch.save(state | {k: v.state_dict() for k, v in parts.items()}, path.with_suffix(".tmp"))
    os.replace(path.with_suffix(".tmp"), path)


def load_state(path, rng, dev, **parts):
    """(epoch, best, log, ema) of save_state's file; the rest is loaded into its owners."""
    state = torch.load(path, map_location=dev, weights_only=False)
    for k, v in parts.items():
        v.load_state_dict(state[k])
    rng.bit_generator.state = state["rng"]
    return state["epoch"], state["best"], state["log"], state["ema"]


# Pseudo-labelled frames whose openness (eye aspect ratio over the recording's median) is
# under this are closing: a blink, a slit, a shut eye.
CLOSING = 0.6


def closing_frames(points):
    """Which of a recording's pseudo-labelled frames [N, 7, 2] show a closing eye; none in a
    recording of a shut one (no open eye to compare with, and no motion)."""
    e = openness(points)
    usual = np.median(e)
    return (e < CLOSING * usual) & (usual > 0.2)


def openness(points):
    """Eye aspect ratio of [N, 7, 2] points."""
    d = lambda a, b: np.linalg.norm(points[:, a] - points[:, b], axis=-1)  # noqa: E731
    return (d(1, 5) + d(2, 4)) / 2 / np.maximum(d(0, 3), 1e-6)


def open_frames(points):
    """Which of a recording's pseudo-labelled frames show an open eye: neither closing nor in
    a recording of a shut one."""
    e = openness(points)
    usual = np.median(e)
    return (e >= CLOSING * usual) & (usual > 0.2)


def inner_frames(points, place):
    """Which of a recording's pseudo-labelled frames show an open eye with the pupil nearer
    the inner corner than place (0: at p0, 1: at p3, along the line between them)."""
    d = points[:, 3] - points[:, 0]
    at = ((points[:, 6] - points[:, 0]) * d).sum(1) / np.maximum((d**2).sum(1), 1e-9)
    return open_frames(points) & (at < place)


# Teachers' pupils (224-crop px): the largest spread of one teacher's votes, and the largest
# distance between two teachers, for a label.
PUPIL_SPREAD, PUPIL_APART = 3.0, 4.0


def agreed_pupils(name, files):
    """(pupils [N, 2], sure [N]) of one recording: the mean of the teachers' (pseudo-label file
    stems in data/NAME/), sure where the eye is open (all say so) and they agree. No label
    on a closing eye: the teachers put a pupil somewhere on a hidden one too."""
    z = [np.load(DATA / name / f"{f}.npz") for f in files]
    p = np.stack([v["points"][:, 6] for v in z]).astype(np.float64)
    sure = np.all([(v["spread"][:, 6] <= PUPIL_SPREAD) & open_frames(v["points"]) for v in z], axis=0)
    apart = np.linalg.norm(p[:, None] - p[None], axis=-1).max((0, 1)) * CROP
    return p.mean(0), sure & (apart <= PUPIL_APART)


def load(names, hand=False, auto_weights=None, hand_share=None, pseudo=None, hand_only=None, pseudo_file="pseudo", closing=None, inner_pupil=0.0, pupil_files=None):
    """auto_weights: 7 factors for the automatic labels per point, against the hand
    corrections (the outline's automatic labels are base LEAP's own points).
    pseudo: (weight, max spread px, max jump px[, points]) to use data/NAME/PSEUDO_FILE.npz
    (leap_ft.teacher pseudo): its outline points replace the automatic ones where they pass, at
    that weight whatever auto_weights says. Hand corrections still win over both.
    hand_only: {name: [point, ...]}: in that recording those points get neither label, so
    only its hand corrections teach them (such as the lids of a recording of a shut eye).
    closing: (max spread px, weight) for the outline pseudo-labels of closing frames, instead
    of pseudo's: the lids really move many pixels a frame there, so the jump limit does not
    apply.
    inner_pupil: in open eyes with the pupil nearer the inner corner than this (inner_frames)
    the pupil is the teachers', at an automatic label's weight, or has no label where they
    disagree: Gen mostly has none there, or takes the lashes beside it for the pupil.
    pupil_files: the pupil from these teachers where they agree (agreed_pupils), at an
    automatic label's weight, and nowhere from the automatic labels."""
    crops, points, weight = [], [], []
    for n in names:
        lab = np.load(DATA / n / "labels.npz")
        auto = lab["weight"].copy()
        if auto_weights is not None:
            auto *= np.asarray(auto_weights, np.float32)
        pts = lab["points"].copy()
        if pseudo is not None and pseudo[0] > 0:
            z = np.load(DATA / n / f"{pseudo_file}.npz")
            ok = (z["spread"] <= pseudo[1]) & (z["jump"] <= pseudo[2])
            shut = np.zeros(len(ok), bool) if closing is None else closing_frames(z["points"])
            if closing is not None:
                ok[shut, :6] = z["spread"][shut, :6] <= closing[0]
            # The pupil only where the automatic labels have one (6 in the points): where Gen
            # has none the eye is mostly closed, and a closed eye has no pupil to label (the
            # teachers still put one somewhere).
            ok[:, 6] &= lab["weight"][:, 6] > 0
            if len(pseudo) > 3:
                ok[:, [k for k in range(7) if k not in pseudo[3]]] = False
            else:
                ok[:, 6] = False
            pts[ok] = z["points"][ok]
            auto[ok] = pseudo[0]
            if closing is not None:
                auto[shut, :6] = np.where(ok[shut, :6], closing[1], auto[shut, :6])
            if inner_pupil:
                far = inner_frames(z["points"], inner_pupil)
                sure = far & (z["spread"][:, 6] <= pseudo[1])
                pts[sure, 6] = z["points"][sure, 6]
                auto[far, 6] = np.where(sure[far], 1.0, 0.0)
        if pupil_files:
            pts[:, 6], sure = agreed_pupils(n, pupil_files)
            auto[:, 6] = sure
        if hand_only and n in hand_only:
            auto[:, hand_only[n]] = 0
        p, w = corrections.apply(n, pts, auto, hand_share) if hand else (pts, auto)
        crops.append(np.load(DATA / n / "crops.npy"))
        points.append(np.nan_to_num(p))
        weight.append(w)
    return np.concatenate(crops), np.concatenate(points), np.concatenate(weight)


def inner_repeats(names, pseudo_file, place, times):
    """Indices, in load(names)' order, to add to an epoch so that every frame of
    inner_frames(place) comes `times` times."""
    out, offset = [], 0
    for n in names:
        points = np.load(DATA / n / f"{pseudo_file}.npz")["points"]
        out.append(offset + np.nonzero(inner_frames(points, place))[0])
        offset += len(points)
    return np.repeat(np.concatenate(out), times - 1)


def extra_names(text, s):
    """--extra's recordings; none of them may be a test (s: the splits) or a training one."""
    extra = [n for n in text.split(",") if n]
    bad = set(extra) & set(s["train"] + s["test_recording"] + s["test_session"] + s.get("glasses", []))
    if bad:
        raise SystemExit(f"--extra: {sorted(bad)} already in a split")
    if extra:
        print(f"--extra: {extra}, {len(hand_frames(extra))} frames with hand labels", flush=True)
    return extra


def parse_hand_only(text, names):
    out = {}
    for item in filter(None, text.split(";")):
        name, pts = item.split(":")
        if name not in names:
            raise SystemExit(f"--hand-only: {name} is not a training recording")
        out[name] = [int(k) for k in pts.split(",")]
    return out


def load_frames(names):
    """Per training frame: whether it is hard, and whether t-1 and t+1 exist next to it."""
    hard, inner = [], []
    for n in names:
        lab = np.load(DATA / n / "labels.npz")
        t = np.load(DATA / n / "times.npy")
        dt = np.diff(t)
        close = dt <= 2 * np.median(dt)
        ok = np.zeros(len(t), bool)
        ok[1:-1] = close[:-1] & close[1:]
        hard.append(lab["hard"])
        inner.append(ok)
    return np.concatenate(hard), np.concatenate(inner)


def hand_set(names):
    """The accepted hand corrections: (crops, points, weight) for scoring."""
    crops, points, weight = [], [], []
    for n in names:
        path = DATA / n / "corrections.json"
        if not path.exists():
            continue
        c = json.loads(path.read_text(encoding="utf-8"))
        idx = sorted(int(k) for k, v in c.items() if v["status"] == "accepted")
        if not idx:
            continue
        frames = np.load(DATA / n / "crops.npy", mmap_mode="r")
        for i in idx:
            pts = c[str(i)]["points"]
            crops.append(np.asarray(frames[i]))
            points.append([p if p is not None else [0, 0] for p in pts])
            weight.append([1.0 if p is not None else 0.0 for p in pts])
    if not crops:
        return None
    return np.stack(crops), np.asarray(points, np.float64), np.asarray(weight, np.float32)


def augment(img, pts, w, rng, info=False, frame=None, to_frame=None, pad=0, worn=None):
    """One 224 crop, its points (0..1) and their weights -> changed alike.
    With info, also the map back: (flipped, 2x3 affine in 0..1 units from the augmented
    image to the (flipped) original).
    frame, to_frame: the crop's whole camera frame and recording.crop_affine of its crop:
    the moved crop is then cut from the frame, as the app would cut it (real pixels where
    the frame has them, the frame's mean past its edge), instead of warping the crop
    with its border repeated. The same moves, points and map back either way.
    worn: with glasses or without, whatever GLASSES says.
    pad: the image comes out (and img, without a frame, goes in) with pad more pixels on
    every side of the crop; points stay in units of the crop."""
    flipped = rng.random() < 0.3
    if flipped:
        if frame is None:
            img = img[:, ::-1]
        pts = pts[FLIP_ORDER] * [-1, 1] + [1, 0]
        w = w[FLIP_ORDER]

    angle = rng.uniform(-AUG["rot"], AUG["rot"])
    scale = rng.uniform(*AUG["scale"])
    shift = np.array([rng.uniform(-AUG["shift_x"], AUG["shift_x"]), rng.uniform(-AUG["shift_y"], AUG["shift_y"])])
    m = cv2.getRotationMatrix2D((CROP / 2, CROP / 2), angle, scale)
    m[:, 2] += shift
    if frame is None:
        mp = m.copy()
        mp[:, 2] += pad - m[:, :2] @ [pad, pad]
        img = cv2.warpAffine(np.ascontiguousarray(img), mp, (CROP + 2 * pad, CROP + 2 * pad), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    else:
        # Output pixel -> (mirrored) crop pixel -> crop pixel -> frame position.
        back = np.vstack([cv2.invertAffineTransform(m), [0, 0, 1]])
        mirror = np.array([[-1.0, 0, CROP - 1], [0, 1, 0], [0, 0, 1]]) if flipped else np.eye(3)
        img = recrop(frame, to_frame @ mirror @ back, pad)
    px = pts * CROP
    pts = (px @ m[:, :2].T + m[:, 2]) / CROP

    # Contrast, brightness and gamma act on each pixel alone, so on the warped 8-bit
    # image they are one 256-entry table: the same values, without a per-pixel power.
    contrast, bright, gamma = rng.uniform(0.75, 1.3), rng.uniform(-0.12, 0.12), rng.uniform(0.75, 1.35)
    lut = np.clip((np.arange(256, dtype=np.float32) / 255 - 0.5) * contrast + 0.5 + bright, 0, 1) ** gamma
    noise = 0.03
    if (GLASSES and rng.random() < GLASSES) if worn is None else worn:
        img = glasses(img, pts * CROP + pad, w, rng, tone=(lut * 255).astype(np.uint8))
        noise *= min(1.0, np.percentile(img[::8, ::8], 95) / 231)  # a dark frame is not a noisier one
    x = lut.astype(np.float32)[img]
    if rng.random() < 0.3:
        x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.5, 1.5))
    if LOWRES and rng.random() < LOWRES:
        side = int(round(CROP * rng.uniform(0.35, 0.75)))
        x = cv2.resize(cv2.resize(x, (side, side), interpolation=cv2.INTER_AREA), (CROP, CROP), interpolation=cv2.INTER_LINEAR)
    # float32 noise: float64 made this the slowest step of a training step.
    x = x + rng.standard_normal(x.shape, dtype=np.float32) * np.float32(rng.uniform(0, noise))
    x = np.clip(x * 255, 0, 255).astype(np.float32)
    if not info:
        return x, pts, w
    inv = cv2.invertAffineTransform(m)
    inv[:, 2] /= CROP
    return x, pts, w, (flipped, inv)


def back_tensors(back):
    """The per-view maps of augment(info=True) as tensors: affine [B, 2, 3], flipped [B]."""
    return torch.tensor(np.stack([inv for _, inv in back]), dtype=torch.float32), torch.tensor([f for f, _ in back])


def unaugment(pred, back):
    """Predictions [B, 7, 2] on augmented views -> the original frame's coordinates.
    back: the list from augment(info=True), or back_tensors() of it."""
    a, flipped = back if isinstance(back, tuple) else back_tensors(back)
    a, flipped = a.to(pred.device, pred.dtype), flipped.to(pred.device)
    q = pred @ a[:, :, :2].transpose(1, 2) + a[:, None, :, 2]
    mirrored = q[:, FLIP_ORDER] * torch.tensor([-1.0, 1.0], device=pred.device, dtype=pred.dtype)
    mirrored = mirrored + torch.tensor([1.0, 0.0], device=pred.device, dtype=pred.dtype)
    return torch.where(flipped[:, None, None], mirrored, q)


def unsup_batch(crops, idx, rng, frames=None, affines=None):
    """For each centre frame t: views t (twice), t-1 and t+1, each augmented on its own."""
    xs, backs = [], []
    dummy_p, dummy_w = np.zeros((7, 2)), np.zeros(7, np.float32)
    for t in idx:
        for j in (t, t, t - 1, t + 1):
            src = {} if frames is None else {"frame": frames[j], "to_frame": affines[j]}
            x, _, _, back = augment(crops[j], dummy_p, dummy_w, rng, info=True, **src)
            xs.append(x)
            backs.append(back)
    return torch.from_numpy(model_input(np.stack(xs))[:, None]), back_tensors(backs)


def unsup_loss(module, x, backs):
    """(equivariance, temporal) in 112-input pixels."""
    q = unaugment(as_points(module(x)), backs).reshape(-1, 4, 7, 2) * SIDE
    a, b, prev, nxt = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    eq = torch.nn.functional.smooth_l1_loss(a, b, beta=1.0, reduction="none").sum(-1).mean()
    centre = (a + b) / 2
    jump = torch.linalg.vector_norm(centre - (prev + nxt) / 2, dim=-1)
    temporal = jump.clamp(max=TEMPORAL_CAP_PX).mean()
    return eq, temporal


def batch(crops, points, weight, idx, rng, frames=None, affines=None):
    xs, ps, ws = [], [], []
    for i in idx:
        src = {} if frames is None else {"frame": frames[i], "to_frame": affines[i]}
        x, p, w = augment(crops[i], points[i], weight[i], rng, **src)
        xs.append(x)
        ps.append(p)
        ws.append(w)
    x = model_input(np.stack(xs))
    return torch.from_numpy(x[:, None]), torch.from_numpy(np.stack(ps).astype(np.float32)), torch.from_numpy(np.stack(ws))


# --along: lid points p1 p2 p4 p5 and the label neighbours that give their lid's direction.
LID, LID_NB = [1, 2, 4, 5], [[0, 2], [1, 3], [3, 5], [4, 0]]
ALONG = 1.0


def loss_fn(out, target, weight, denom=None):
    """Weighted mean; denom: the whole batch's weight sum when this is one chunk of it.
    With ALONG < 1 a lid point's error along its lid (the direction between its labelled
    neighbours) counts ALONG times, its error across the lid fully: where along the lid a
    point sits is a matter of habit, the lid line is not."""
    diff = as_points(out) * SIDE - target * SIDE
    if ALONG >= 1:
        d = torch.nn.functional.smooth_l1_loss(diff, torch.zeros_like(diff), beta=1.0, reduction="none").sum(-1)
        return (d * weight).sum() / (weight.sum().clamp(min=1) if denom is None else denom)
    nb = torch.tensor(LID_NB, device=diff.device)
    t = target[:, nb[:, 1]] - target[:, nb[:, 0]]
    t = t / t.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    ok = (weight[:, nb[:, 0]] > 0) & (weight[:, nb[:, 1]] > 0)
    dl = diff[:, LID]
    along = (dl * t).sum(-1)
    across = dl[..., 1] * t[..., 0] - dl[..., 0] * t[..., 1]
    rot = torch.stack([along, across], -1)
    diff = diff.clone()
    diff[:, LID] = torch.where(ok[..., None], rot, dl)
    d = torch.nn.functional.smooth_l1_loss(diff, torch.zeros_like(diff), beta=1.0, reduction="none")
    scale = torch.ones_like(d)
    scale[:, LID, 0] = torch.where(ok, torch.full_like(along, ALONG), torch.ones_like(along))
    d = (d * scale).sum(-1)
    return (d * weight).sum() / (weight.sum().clamp(min=1) if denom is None else denom)


@torch.no_grad()
def predict(module, crops, chunk=64):
    dev = next(module.parameters()).device
    out = []
    for s in range(0, len(crops), chunk):
        x = torch.from_numpy(model_input(crops[s : s + chunk])[:, None]).to(dev)
        out.append(as_points(module(x)).cpu().numpy())
    return np.concatenate(out)


def catmull(ctrl, n=24):
    """Uniform Catmull-Rom through ctrl [K, 2] (ends repeated) -> dense polyline."""
    c = np.vstack([ctrl[:1], ctrl, ctrl[-1:]])
    t = np.linspace(0, 1, n, endpoint=False)[:, None]
    segs = [0.5 * (2 * c[i] + (c[i + 1] - c[i - 1]) * t + (2 * c[i - 1] - 5 * c[i] + 4 * c[i + 1] - c[i + 2]) * t**2
                   + (3 * c[i] - c[i - 1] - 3 * c[i + 1] + c[i + 2]) * t**3) for i in range(1, len(c) - 2)]
    return np.vstack(segs + [ctrl[-1:]])


def at_t(curve, p0, p3, t):
    """The first point of curve whose projection on p0 -> p3 reaches fraction t."""
    d = p3 - p0
    s = (curve - p0) @ d / max(d @ d, 1e-12)
    s = s - t
    k = np.nonzero(np.sign(s[:-1]) != np.sign(s[1:]))[0]
    if not len(k):
        return None
    k = k[0]
    f = s[k] / (s[k] - s[k + 1])
    return curve[k] + f * (curve[k + 1] - curve[k])


def rule_lids(points, weight, idx):
    """--rule-lids: on open-eye hand frames, p2 and p4 moved along their labelled lid to
    a fixed rule puts them (p2 at t 0.55 of p0 -> p3, p4 half way from p5 to p3),
    the lid line itself unchanged. p1 and p5 are features (shoulder, low point), kept."""
    moved = 0
    for i in idx:
        if not (weight[i, :6] > 0).all():
            continue
        P = points[i].astype(np.float64)
        p0, p3 = P[0], P[3]
        d = p3 - p0
        L = np.linalg.norm(d)
        ear = (np.linalg.norm(P[1] - P[5]) + np.linalg.norm(P[2] - P[4])) / 2 / max(L, 1e-9)
        if ear < 0.15:
            continue
        t5 = (P[5] - p0) @ d / (L * L)
        q2 = at_t(catmull(P[[0, 1, 2, 3]]), p0, p3, 0.55)
        q4 = at_t(catmull(P[[3, 4, 5, 0]])[::-1], p0, p3, (t5 + 1) / 2)
        if q2 is not None and q4 is not None:
            points[i, 2], points[i, 4] = q2, q4
            moved += 1
    return moved


def hand_frames(names):
    """Indices, in load(names)' order, of the frames with an accepted hand correction."""
    out, offset = [], 0
    for n in names:
        path = DATA / n / "corrections.json"
        if path.exists():
            c = json.loads(path.read_text(encoding="utf-8"))
            out += [offset + int(k) for k, v in c.items() if v["status"] == "accepted"]
        offset += len(np.load(DATA / n / "times.npy"))
    return np.array(sorted(out), int)


def score(pred, points, weight):
    """Errors in 224-crop pixels: pupil (median, p90) and outline (median) where labelled."""
    err = np.hypot(*((pred - points) * CROP).transpose(2, 0, 1))
    pupil = err[:, 6][weight[:, 6] > 0]
    outline = err[:, :6][weight[:, :6] >= 1]
    _, _, accepted = app.run(pred)
    corner = {f"p{k}_med": round(float(np.median(err[:, k][weight[:, k] >= 1])), 2) for k in (0, 3) if (weight[:, k] >= 1).any()}
    return {
        "pupil_med": round(float(np.median(pupil)), 2),
        "pupil_p90": round(float(np.percentile(pupil, 90)), 2),
        "outline_med": round(float(np.median(outline)), 2),
        **corner,
        "accepted": round(float(accepted.mean()), 3),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--name", default="ft1")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outline-weight", type=float, default=1.0, help="weight of points 0-5 against the pupil")
    ap.add_argument("--unsup", type=float, default=0.0, help="weight of the equivariance and temporal terms")
    ap.add_argument("--unsup-batch", type=int, default=16, help="centre frames per step (4 views each)")
    ap.add_argument("--train-on-hand", action="store_true", help="train on the hand corrections instead of scoring them")
    ap.add_argument("--auto-weights", default="1,1,1,1,1,1,1", help="per-point factors for the automatic labels, p0..p6")
    ap.add_argument("--hand-weight", type=float, default=None, help="weight of the hand corrections (default corrections.REVIEWED_WEIGHT)")
    ap.add_argument(
        "--select",
        default="labels",
        choices=["labels", "pupil"],
        help="best epoch by pupil + outline against the validation labels, or by the pupil only "
        "(the outline labels are base LEAP's, so they penalise moving the outline away from it)",
    )
    ap.add_argument("--pseudo", type=float, default=0.0, help="weight of the pseudo-labels (leap_ft.teacher pseudo); 0: not used")
    ap.add_argument("--pseudo-spread", type=float, default=6.0, help="pseudo-labels with the teachers further apart (224 px) are not used")
    ap.add_argument(
        "--pseudo-points",
        default="0,1,2,3,4,5",
        help="points that take pseudo-labels (6: the pupil, only where the automatic labels have one); the rest keep the automatic labels",
    )
    ap.add_argument("--pseudo-file", default="pseudo", help="pseudo-label file stem in data/NAME/ (leap_ft.teacher pseudo --out)")
    ap.add_argument("--extra", default="", help="comma-separated recordings outside the splits' training ones to train on too (pseudo-labels, Gen pupils, --unsup); no longer a test after that")
    ap.add_argument("--pseudo-jump", type=float, default=3.0, help="pseudo-labels further from their +-2 frame median (224 px) are not used")
    ap.add_argument("--glasses", type=float, default=0.0, help="share of the training images (real, synthetic, --unsup) that get the shadows, reflections, pale lashes, defocus and haze of glasses (leap_ft.glasses)")
    ap.add_argument("--level", action="store_true", help="set every input's brightness first (base.level); part of the exported model")
    ap.add_argument("--resume", action="store_true", help="go on after the last whole epoch of an interrupted run of the same --name and options (runs/NAME/state.pt); from the start without one")
    ap.add_argument("--closing-spread", type=float, default=0.0, help="closing frames (openness under CLOSING): outline pseudo-labels with a spread up to this (224 px) are used, whatever their jump; 0: as every other frame")
    ap.add_argument("--closing-weight", type=float, default=None, help="weight of those (default: --pseudo)")
    ap.add_argument("--inner-pupil", type=float, default=0.0, help="with --pseudo: open eyes whose pupil is nearer the inner corner than this (0: at p0, 1: at p3) take the teachers' pupil instead of the automatic label; 0: off")
    ap.add_argument("--pupil-files", default="", help="comma-separated pseudo-label file stems of teachers: the pupil from them where they agree, on open eyes, instead of the automatic labels (agreed_pupils)")
    ap.add_argument("--inner-repeat", default="", help="PLACE,N: such frames nearer than PLACE come N times an epoch, e.g. 0.21,3")
    ap.add_argument(
        "--hand-only",
        default="",
        help="NAME:P,P;NAME:P...: in that recording these points learn only from its hand corrections",
    )
    ap.add_argument("--hand-per-batch", type=int, default=0, help="hand-corrected frames drawn into every batch on top of the shuffled order (with --train-on-hand)")
    ap.add_argument("--hand-share", type=float, default=None, help="train on this share of the hand corrections (learning curve)")
    ap.add_argument("--aug", default="normal", choices=["normal", "wide", "xwide"], help="geometric augmentation range")
    ap.add_argument("--source", default="crops", choices=["crops", "frames"], help="move the crop within itself, or cut it again from the camera frame")
    ap.add_argument("--freeze", default="", help="comma-separated layer-name prefixes to keep fixed, e.g. conv1,conv2,conv3,block3")
    ap.add_argument("--chunk", type=int, default=0, help="images per forward pass (0: 32 on CUDA cards under 6 GB, else the whole batch)")
    ap.add_argument("--amp", default="", choices=["", "fp16", "bf16"], help="CUDA: mixed precision, channels-last")
    ap.add_argument("--init", default="", help="start from this state_dict (e.g. runs/NAME/best.pt) instead of base LEAP")
    ap.add_argument("--synth", default="", help="synthetic dataset (data/NAME, see README) to mix in")
    ap.add_argument("--synth-share", type=float, default=0.15, help="share of every supervised batch drawn from --synth")
    ap.add_argument("--synth-weights", default="1,0.4,0.4,1,0.4,0.4,1", help="per-point weights of the synthetic labels, p0..p6")
    ap.add_argument("--l2sp", type=float, default=0.0, help="decoupled weight decay toward base LEAP's weights instead of toward zero (rate lr x this); 0: plain AdamW decay")
    ap.add_argument("--l2sp-free", default="", help="comma-separated layer-name prefixes --l2sp leaves free (no decay at all), e.g. conv6_1,conv7,conv8,fc")
    ap.add_argument("--ema", type=float, default=0.0, help="also keep an exponential moving average of the weights with this decay per step (saved as ema.pt)")
    ap.add_argument("--lowres", type=float, default=0.0, help="share of training views shrunk and scaled back up (other, lower-resolution cameras)")
    ap.add_argument("--along", type=float, default=1.0, help="weight of a lid point's error along its lid (across it: 1)")
    ap.add_argument("--norm-lids", action="store_true", help="move the hand labels' p2 p4 along their lid to one fixed place (leap_ft.lidnorm)")
    ap.add_argument("--norm-shoulders", action="store_true", help="with --norm-lids, p1 p5 to the lidnorm shoulders first")
    ap.add_argument("--rule-lids", action="store_true", help="move the hand labels' p2 p4 along their lid to fixed places (rule_lids)")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda", "dml", "auto"], help="see device.py before using dml")
    args = ap.parse_args()

    # Leave cores free so the desktop stays usable.
    torch.set_num_threads(max(2, (os.cpu_count() or 4) - 4))
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    out_dir = REPO / "runs" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    s = splits()
    if args.extra:
        s["train"] = s["train"] + extra_names(args.extra, s)
    if args.pupil_files and args.inner_pupil:
        raise SystemExit("--pupil-files already covers what --inner-pupil does")
    if args.hand_weight is not None:
        corrections.REVIEWED_WEIGHT = args.hand_weight
    crops, points, weight = load(
        s["train"],
        hand=args.train_on_hand,
        auto_weights=[float(v) for v in args.auto_weights.split(",")],
        hand_share=args.hand_share,
        pseudo=(args.pseudo, args.pseudo_spread, args.pseudo_jump, [int(k) for k in args.pseudo_points.split(",") if k]),
        hand_only=parse_hand_only(args.hand_only, s["train"]),
        pseudo_file=args.pseudo_file,
        closing=(args.closing_spread, args.pseudo if args.closing_weight is None else args.closing_weight) if args.closing_spread else None,
        inner_pupil=args.inner_pupil,
        pupil_files=[f for f in args.pupil_files.split(",") if f],
    )
    weight[:, :6] *= args.outline_weight
    use = np.nonzero(weight.sum(1) > 0)[0]
    if args.inner_repeat:
        place, times = args.inner_repeat.split(",")
        more = inner_repeats(s["train"], args.pseudo_file, float(place), int(times))
        more = more[weight[more, 6] > 0]
        print(f"--inner-repeat: {len(np.unique(more))} frames with a pupil label under {place}, {times} times an epoch", flush=True)
        use = np.r_[use, more]
    # Every batch gets hand_per_batch hand-corrected frames, the rest from the shuffled
    # order: the few corrections otherwise come by once an epoch among many thousand frames.
    hand_idx = np.zeros(0, int)
    if args.hand_per_batch:
        assert args.train_on_hand and args.hand_share is None and 0 < args.hand_per_batch < args.batch
        hand_idx = hand_frames(s["train"])
        hand_idx = hand_idx[weight[hand_idx].sum(1) > 0]
        print(f"{len(hand_idx)} hand-corrected frames, {args.hand_per_batch} in every batch", flush=True)
    if args.norm_lids:
        from leap_ft import lidnorm

        n = lidnorm.normalize_set(points, weight, hand_frames(s['train']), shoulders=args.norm_shoulders)
        print(f"--norm-lids: p2 p4{' p1 p5' if args.norm_shoulders else ''} moved on {n} hand frames", flush=True)
    if args.rule_lids:
        print(f"--rule-lids: p2 p4 moved on {rule_lids(points, weight, hand_frames(s['train']))} hand frames", flush=True)
    global ALONG, LOWRES, GLASSES
    ALONG = args.along
    LOWRES = args.lowres
    GLASSES = args.glasses
    synth = None
    n_synth = 0
    if args.synth:
        assert 0 < args.synth_share < 1
        sw = np.load(DATA / args.synth / "weights.npy") * np.asarray([float(v) for v in args.synth_weights.split(",")], np.float32)
        synth = (np.load(DATA / args.synth / "crops.npy"), np.load(DATA / args.synth / "points.npy").astype(np.float64), sw.astype(np.float32))
        n_synth = int(round((args.batch - args.hand_per_batch) * args.synth_share))
        print(f"{len(synth[0])} synthetic crops from {args.synth}, {n_synth} in every batch", flush=True)
    step_size = args.batch - args.hand_per_batch - n_synth
    hard, inner = load_frames(s["train"])
    frames = affines = None
    if args.source == "frames":
        frames = np.concatenate([np.load(DATA / n / "frames.npy") for n in s["train"]])
        affines = np.concatenate(
            [np.repeat(crop_affine(json.loads((DATA / n / "meta.json").read_text(encoding="utf-8"))["crop"])[None], len(np.load(DATA / n / "times.npy")), 0) for n in s["train"]]
        )
        assert len(frames) == len(affines) == len(crops)
        crops = frames  # augment cuts every crop from its frame; the stored ones would be 0.6 GB unused
    pool_hard, pool_easy = np.nonzero(hard & inner)[0], np.nonzero(~hard & inner)[0]
    val = {n: load([n]) for n in s["test_recording"]}
    # Hand corrections of held-out recordings are always scored; the training
    # recordings' ones too unless they are trained on.
    held_out = s["test_recording"] + s["test_session"]
    hand = hand_set(held_out if args.train_on_hand else s["train"] + held_out)
    if hand is not None:
        val["hand"] = hand

    if args.aug == "wide":
        AUG.update(AUG_WIDE)
    elif args.aug == "xwide":
        AUG.update(AUG_XWIDE)
    dev = device.pick(args.device)
    print("device", dev, flush=True)
    module = load_torch()
    if args.init:
        module.load_state_dict(torch.load(args.init, weights_only=True))
        print("init from", args.init, flush=True)
    if args.level:
        module = levelled(module)
    module = module.to(dev)
    # A 3 GB card holds about 64 images' activations; past that Windows spills to system
    # memory. A whole fp32 step takes about 2.5 GB.
    small = dev.type == "cuda" and torch.cuda.get_device_properties(dev).total_memory < 6 * 2**30
    chunk = args.chunk or (32 if small else 1 << 30)
    amp = bool(args.amp) and dev.type == "cuda"
    half = torch.bfloat16 if args.amp == "bf16" else torch.float16
    if args.amp and not amp:
        print("--amp is for CUDA only; running fp32", flush=True)
    if amp:
        module = module.to(memory_format=torch.channels_last)
    # fp32 means fp32: Ampere and later would run convolutions in TF32 by default.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    scaler = torch.amp.GradScaler("cuda", enabled=amp and half == torch.float16)

    def fwd(xb):
        if amp:
            xb = xb.to(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=half, enabled=amp):
            out = module(xb)
        return out.float()

    base_scores = {n: score(predict(module.eval(), v[0]), v[1], v[2]) for n, v in val.items()}
    print("base", base_scores, flush=True)

    # Frozen early layers: their high-resolution backward pass is a big share of a step.
    prefixes = tuple(f for f in args.freeze.split(",") if f)
    frozen = [n for n, q in module.named_parameters() if prefixes and n.split("/")[0].startswith(prefixes)]
    for n, q in module.named_parameters():
        q.requires_grad_(n not in frozen)
    if frozen:
        print(f"frozen {len(frozen)} parameter tensors: {sorted({n.split('/')[0] for n in frozen})}", flush=True)
    trainable = [q for q in module.parameters() if q.requires_grad]
    if dev.type == "cuda":
        # The fused CUDA AdamW: the same update, 10x faster a step than device.AdamW's.
        opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0 if args.l2sp else 1e-4, fused=True)
        torch.backends.cudnn.benchmark = True
    else:
        opt = device.AdamW(trainable, lr=args.lr, weight_decay=0.0 if args.l2sp else 1e-4)
    steps = args.epochs * math.ceil(len(use) / step_size)
    warm = steps // 20
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda k: (k + 1) / warm if k < warm else 0.5 * (1 + math.cos(math.pi * (k - warm) / (steps - warm)))
    )

    # --l2sp: a fine-tune drifts from base LEAP and may lose some of its accuracy on other
    # eyes; decaying toward the base weights instead of toward zero keeps
    # what the task does not need to change (L2-SP, Li et al. 2018, decoupled as in AdamW).
    free = tuple(f for f in args.l2sp_free.split(",") if f)
    anchored = [q for n, q in module.named_parameters() if q.requires_grad and not (free and n.split("/")[0].startswith(free))]
    anchor = [q.detach().clone() for q in anchored] if args.l2sp else None
    if args.l2sp and free:
        print(f"--l2sp on {len(anchored)} of {len(trainable)} parameter tensors (free: {free})", flush=True)
    ema = {k: v.detach().clone().float() for k, v in module.state_dict().items()} if args.ema else None

    log = {"args": vars(args), "train_frames": int(len(use)), "synth_crops": 0 if synth is None else len(synth[0]), "hard_frames": int(len(pool_hard)), "base": base_scores, "epochs": []}
    best = None
    first = 0
    state_path = out_dir / "state.pt"
    parts = {"module": module, "opt": opt, "sched": sched, "scaler": scaler}
    if args.resume and state_path.exists():
        epoch, best, log, ema = load_state(state_path, rng, dev, **parts)
        first = epoch + 1
        print(f"resumed after epoch {epoch}", flush=True)
    for epoch in range(first, args.epochs):
        start = time.time()
        module.train()
        order = rng.permutation(use)
        total, total_eq, total_tmp = 0.0, 0.0, 0.0

        def prepare(k, seed):
            # Its own generator, so the prefetch thread doesn't share one with the loop.
            r = np.random.default_rng(seed)
            idx = order[k : k + step_size]
            if len(hand_idx):
                idx = np.r_[idx, r.choice(hand_idx, min(args.hand_per_batch, len(hand_idx)), replace=False)]
            sup = batch(crops, points, weight, idx, r, frames, affines)
            if n_synth:
                syn = batch(*synth, r.choice(len(synth[0]), n_synth, replace=False), r)
                sup = tuple(torch.cat([a, b]) for a, b in zip(sup, syn))
            if args.unsup <= 0:
                return sup, None
            n_hard = int(round(args.unsup_batch * HARD_SHARE)) if len(pool_hard) else 0
            idx = np.r_[r.choice(pool_hard, n_hard), r.choice(pool_easy, args.unsup_batch - n_hard)].astype(int)
            return sup, unsup_batch(crops, idx, r, frames, affines)

        starts = list(range(0, len(order), step_size))
        seeds = rng.integers(0, 2**63, len(starts))
        pool = ThreadPoolExecutor(PREFETCH)
        ahead = [pool.submit(patient, prepare, starts[j], seeds[j]) for j in range(min(PREFETCH, len(starts)))]
        for j, k in enumerate(starts):
            (x, p, w), unsup = ahead.pop(0).result()
            if j + PREFETCH < len(starts):
                ahead.append(pool.submit(patient, prepare, starts[j + PREFETCH], seeds[j + PREFETCH]))
            # In chunks of at most `chunk` images, gradients summed: the same step as the
            # whole batch at once, in less memory.
            x, p, w = x.to(dev), p.to(dev), w.to(dev)
            opt.zero_grad()
            denom = w.sum().clamp(min=1)
            step_loss = 0.0
            for c in range(0, len(x), chunk):
                part = loss_fn(fwd(x[c : c + chunk]), p[c : c + chunk], w[c : c + chunk], denom)
                scaler.scale(part).backward()
                step_loss += float(part.detach())
            if unsup is not None:
                ux, (aff, flipped) = unsup
                centres, per = len(ux) // 4, max(1, chunk // 4)
                eq_sum, tmp_sum = 0.0, 0.0
                for c in range(0, centres, per):
                    end = min(centres, c + per)
                    views = slice(4 * c, 4 * end)
                    eq, tmp = unsup_loss(fwd, ux[views].to(dev), (aff[views], flipped[views]))
                    share = (end - c) / centres
                    scaler.scale(args.unsup * (eq + tmp) * share).backward()
                    eq_sum += float(eq.detach()) * share
                    tmp_sum += float(tmp.detach()) * share
                step_loss += args.unsup * (eq_sum + tmp_sum)
                total_eq += eq_sum * len(x)
                total_tmp += tmp_sum * len(x)
            scaler.step(opt)
            scaler.update()
            if anchor is not None:
                with torch.no_grad():
                    rate = opt.param_groups[0]["lr"] * args.l2sp
                    torch._foreach_lerp_(anchored, anchor, min(1.0, rate))
            if ema is not None:
                with torch.no_grad():
                    for k, v in module.state_dict().items():
                        if v.dtype.is_floating_point:
                            ema[k].lerp_(v.float(), 1 - args.ema)
                        else:
                            ema[k].copy_(v)
            sched.step()
            total += step_loss * len(x)
        pool.shutdown()

        module.eval()
        scores = {n: score(predict(module, v[0]), v[1], v[2]) for n, v in val.items()}
        # Pupil error is what the fine-tune is for; the outline must not get worse. The
        # hand set is reported only: too few frames to pick epochs on.
        outline = 0.5 if args.select == "labels" else 0.0
        key = sum(v["pupil_med"] + outline * v["outline_med"] for n, v in scores.items() if n != "hand")
        entry = {
            "epoch": epoch,
            "loss": round(total / len(order), 4),
            "eq": round(total_eq / len(order), 4),
            "temporal": round(total_tmp / len(order), 4),
            "val": scores,
            "key": round(key, 3),
            "s": round(time.time() - start),
        }
        log["epochs"].append(entry)
        print(entry, flush=True)
        if best is None or key < best:
            best = key
            torch.save({k: v.cpu().contiguous() for k, v in module.state_dict().items()}, out_dir / "best.pt")
            log["best_epoch"] = epoch
        (out_dir / "log.json").write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
        save_state(state_path, epoch, best, log, rng, ema, **parts)

    torch.save({k: v.cpu().contiguous() for k, v in module.state_dict().items()}, out_dir / "last.pt")
    if ema is not None:
        torch.save({k: v.cpu().contiguous() for k, v in ema.items()}, out_dir / "ema.pt")
    module = module.cpu().to(memory_format=torch.contiguous_format)
    export(module, str(out_dir / "leap-ft-last.onnx"), note=f"fine-tuned on side-camera recordings ({args.name}, last epoch)")
    module.load_state_dict(torch.load(out_dir / "best.pt", weights_only=True))
    diff = export(module, str(out_dir / "leap-ft.onnx"), note=f"fine-tuned on side-camera recordings ({args.name})")
    print("exported, max diff vs PyTorch", diff)
    state_path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
