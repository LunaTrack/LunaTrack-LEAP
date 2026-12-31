"""Reads LunaTrack .ltrec recordings and makes the eye crops exactly as the app does.

Mirrors the app's recording reader and its preprocessing:
- file: magic "LTREC\\0\\0", a version byte, a u32 header length, a JSON header, then
  tagged little-endian records: 1 = frame (stream u8, t_us u64, 224x224 gray),
  2 = crop change (camera u8, t_us u64, centre x, centre y, width, height, angle f32).
- crop (`apply_crop`): each output pixel centre goes through the crop's turned axes into
  the frame and is read bilinearly in f32, rounded by +0.5; outside the frame it gets
  the frame's mean, rounded.
- model input (`Resizer`): bilinear to the model side, kept as floats times 1/255. From
  224 to 112 every output sits exactly between four pixels, so it is their mean.
"""

import json
import struct

import numpy as np

MAGIC = b"LTREC\0\0"
SIDE = 224
TAG_FRAME = 1
TAG_CROP = 2


def read(path):
    """Returns (header, frames, crops).

    frames: list of (stream, t_us, uint8[224, 224]); crops: list of (camera, t_us, crop).
    A file cut mid-record stops at the cut, like the app's reader.
    """
    with open(path, "rb") as f:
        data = f.read()
    if data[:7] != MAGIC:
        raise ValueError(f"{path}: not a LunaTrack recording")

    (length,) = struct.unpack_from("<I", data, 8)
    header = json.loads(data[12 : 12 + length])
    pos = 12 + length

    frames, crops = [], []
    pixels = SIDE * SIDE
    while pos < len(data):
        tag = data[pos]
        pos += 1

        if tag == TAG_FRAME:
            if pos + 9 + pixels > len(data):
                break
            stream, t_us = struct.unpack_from("<BQ", data, pos)
            pos += 9
            frames.append((stream, t_us, np.frombuffer(data, np.uint8, pixels, pos).reshape(SIDE, SIDE)))
            pos += pixels
        elif tag == TAG_CROP:
            if pos + 29 > len(data):
                break
            camera, t_us = struct.unpack_from("<BQ", data, pos)
            cx, cy, w, h, a = struct.unpack_from("<5f", data, pos + 9)
            pos += 29
            crops.append((camera, t_us, {"centerX": cx, "centerY": cy, "width": w, "height": h, "angleDeg": a}))
        else:
            raise ValueError(f"{path}: unknown record {tag} at {pos - 1}")

    return header, frames, crops


def is_full(crop):
    return (crop["centerX"], crop["centerY"], crop["width"], crop["height"], crop["angleDeg"]) == (
        SIDE / 2,
        SIDE / 2,
        SIDE,
        SIDE,
        0.0,
    )


class Cropper:
    """apply_crop for one crop, with the sampling positions worked out once."""

    def __init__(self, crop):
        self.full = is_full(crop)
        if self.full:
            return

        f32 = np.float32
        side, half = f32(SIDE), f32(SIDE / 2)
        angle = f32(crop["angleDeg"]) * f32(np.pi / 180)
        sin, cos = f32(np.sin(angle)), f32(np.cos(angle))

        o = np.arange(SIDE, dtype=f32) + f32(0.5) - half
        t = (o * (f32(crop["height"]) / side))[:, None]
        s = (o * (f32(crop["width"]) / side))[None, :]
        sx = f32(crop["centerX"]) + s * cos - t * sin
        sy = f32(crop["centerY"]) + s * sin + t * cos
        self.inside = (sx >= 0) & (sx < side) & (sy >= 0) & (sy < side)

        # sample_bilinear at (x - 0.5, y - 0.5), up to half a pixel past the edge = the edge.
        x = np.maximum(sx - f32(0.5), 0)
        y = np.maximum(sy - f32(0.5), 0)
        last = SIDE - 1
        self.x0 = np.minimum(x.astype(np.int64), last)
        self.y0 = np.minimum(y.astype(np.int64), last)
        self.x1 = np.minimum(self.x0 + 1, last)
        self.y1 = np.minimum(self.y0 + 1, last)
        self.wx = x - self.x0.astype(f32)
        self.wy = y - self.y0.astype(f32)

    def __call__(self, frame):
        if self.full:
            return frame.copy()

        f32 = np.float32
        src = frame.astype(f32)
        one = f32(1)
        top = src[self.y0, self.x0] * (one - self.wx) + src[self.y0, self.x1] * self.wx
        bottom = src[self.y1, self.x0] * (one - self.wx) + src[self.y1, self.x1] * self.wx
        out = (top * (one - self.wy) + bottom * self.wy + f32(0.5)).astype(np.uint8)

        count = SIDE * SIDE
        out[~self.inside] = (int(frame.astype(np.uint32).sum()) + count // 2) // count
        return out


def eye_crops(path, camera):
    """The camera's crops as the app made them while recording: (uint8[N, 224, 224], t_us[N])."""
    header, frames, crops = read(path)
    frames = [f for f in frames if f[0] == camera]
    changes = sorted([(t, c) for cam, t, c in crops if cam == camera], key=lambda x: x[0])

    cropper = Cropper(header["crops"][camera])
    out = np.empty((len(frames), SIDE, SIDE), np.uint8)
    times = np.empty(len(frames), np.int64)
    for i, (_, t, frame) in enumerate(frames):
        while changes and changes[0][0] <= t:
            cropper = Cropper(changes.pop(0)[1])
        out[i] = cropper(frame)
        times[i] = t
    return out, times


def model_input(crops, side=112):
    """The app's Resizer from 224 to `side`, times 1/255: float32 [N, side, side]."""
    crops = np.asarray(crops, np.float32)
    if side * 2 == SIDE:
        n = crops.shape[0]
        return crops.reshape(n, side, 2, side, 2).mean(axis=(2, 4), dtype=np.float32) * np.float32(1 / 255)
    raise ValueError("only 224 -> 112 is needed for LEAP")


def crop_affine(crop):
    """3x3 map from a crop's pixel index (u, v) to the frame position Cropper reads it
    at, in pixel-index units (cv2's convention): Cropper turns each output pixel centre
    into the frame and samples bilinearly half a pixel back."""
    angle = np.radians(crop["angleDeg"])
    cos, sin = np.cos(angle), np.sin(angle)
    kx, ky = crop["width"] / SIDE, crop["height"] / SIDE
    c = 0.5 - SIDE / 2
    return np.array(
        [
            [cos * kx, -sin * ky, crop["centerX"] - 0.5 + (cos * kx - sin * ky) * c],
            [sin * kx, cos * ky, crop["centerY"] - 0.5 + (sin * kx + cos * ky) * c],
            [0.0, 0.0, 1.0],
        ]
    )


def recrop(frame, to_frame, pad=0):
    """A 224 crop of the frame, output pixel (u, v) read at to_frame @ (u, v, 1); outside
    the frame the frame's mean, as Cropper does (cv2 blends the last half pixel). With pad
    the same crop and pad more pixels on every side."""
    import cv2

    fill = float(int(frame.astype(np.uint32).sum() + SIDE * SIDE // 2) // (SIDE * SIDE))
    return cv2.warpAffine(
        np.ascontiguousarray(frame),
        np.ascontiguousarray(to_frame[:2] @ np.array([[1.0, 0, -pad], [0, 1, -pad], [0, 0, 1]]), np.float64),
        (SIDE + 2 * pad, SIDE + 2 * pad),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=fill,
    )


def camera_frames(path, camera):
    """The camera's whole frames, uncropped: uint8 [N, 224, 224]."""
    _, frames, _ = read(path)
    return np.stack([f for s, _, f in frames if s == camera])
