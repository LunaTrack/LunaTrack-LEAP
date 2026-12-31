"""The base model: EyeTrackVR's LEAP (`pfld-sim.onnx`), loaded as a trainable PyTorch module.

LEAP's contract, which every export keeps:
  input  "input_1"   [1, 1, 112, 112] float, the eye crop in gray 0..1
  output "output_1"  [1, 14] = 7 (x, y) in 0..1 of the crop: 0 corner, 1-2 upper lid,
                     3 other corner, 4-5 lower lid, 6 pupil. Points go by image
                     position (0 is the image-left corner), not by anatomy.

The ONNX converts with onnx2torch after one patch: the export hard-codes batch 1 in 7
Reshape nodes (the squeeze-excite blocks and the head), so training batches fail. Their
first dimension becomes 0, which ONNX reads as "keep the input's". Batch norm was folded
into the convolutions at export, so there is none to retrain.
"""

import hashlib
import json
import os
from pathlib import Path

import onnx
import torch
from onnx import numpy_helper
from onnx2torch import convert

# pfld-sim.onnx as shipped in EyeTrackVR's repo (eyetrackapp/assets/models/). A different file may still work, but nothing here was tested on it.
BASE_SHA256 = "517fde97c0c5f951bfce396b6bc64c24b695a0558f3797766ad0bc9158db0408"

SIDE = 112
POINTS = 7
INPUT_NAME = "input_1"
OUTPUT_NAME = "output_1"
OPSET = 17

# Levelled models: the input is multiplied so that its LEVEL_SHARE percentile (skin, on every
# crop) sits at LEVEL_TO, the training crops' median. 95 %, not 99: a few reflections would
# otherwise count as the picture's white. Only a gain: moving the black point too made a shut
# eye, which has no pupil, read more open.
LEVEL_SHARE = 0.95
LEVEL_TO = 231 / 255
LEVEL_MAX_GAIN = 8.0

REPO = Path(__file__).resolve().parent.parent


def base_path(path=None):
    """The base model's path: the argument, else $LEAP_BASE_MODEL, else models/pfld-sim.onnx."""
    return Path(path or os.environ.get("LEAP_BASE_MODEL") or REPO / "models" / "pfld-sim.onnx")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_base(path):
    """Refuses a base model that isn't the tested pfld-sim.onnx."""
    got = sha256(path)
    if got != BASE_SHA256:
        raise ValueError(f"{path}: SHA-256 {got} is not the tested pfld-sim.onnx ({BASE_SHA256})")


def load_onnx(path=None, check=True):
    """The base ONNX with its batch-1 reshapes patched to keep the batch size."""
    path = base_path(path)
    if check:
        check_base(path)
    model = onnx.load(path)

    inits = {t.name: t for t in model.graph.initializer}
    consts = {n.output[0]: n for n in model.graph.node if n.op_type == "Constant"}
    patched = 0
    for node in model.graph.node:
        if node.op_type != "Reshape":
            continue
        name = node.input[1]
        tensor = inits[name] if name in inits else consts[name].attribute[0].t
        shape = numpy_helper.to_array(tensor).copy()
        if shape[0] == 1:
            shape[0] = 0
            tensor.CopyFrom(numpy_helper.from_array(shape, tensor.name))
            patched += 1

    # The known export has exactly 7; another count means a different graph.
    if check and patched != 7:
        raise ValueError(f"expected 7 batch-1 reshapes, patched {patched}")
    return model


def load_torch(path=None, check=True):
    """The base model as a PyTorch module (onnx2torch GraphModule), in eval mode."""
    return convert(load_onnx(path, check)).eval()


def level(x):
    """[B, 1, 112, 112] in 0..1 -> the same with each image's brightness set, still in 0..1."""
    v = x.flatten(1)
    bright = v.topk(round(SIDE * SIDE * (1 - LEVEL_SHARE)), dim=1).values.amin(1)
    gain = LEVEL_TO / bright.clamp(min=LEVEL_TO / LEVEL_MAX_GAIN)
    return (x * gain[:, None, None, None]).clamp(max=1.0)


def levelled(module):
    """The module with level() in front of it, in every call and in its ONNX export; its
    weights and their names stay the same."""
    module.register_forward_pre_hook(lambda _, args: (level(args[0]),))
    return module


def load_run(checkpoint, base=None):
    """A checkpoint of leap_ft.train as a module: levelled if it was trained so (the "level"
    of its log.json), and only then."""
    checkpoint = Path(checkpoint)
    module = load_torch(base)
    module.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    log = checkpoint.parent / "log.json"
    if log.exists() and json.loads(log.read_text(encoding="utf-8"))["args"].get("level"):
        module = levelled(module)
    return module.eval()


def as_points(output):
    """[B, 14] -> [B, 7, 2]."""
    return output.reshape(-1, POINTS, 2)


@torch.no_grad()
def predict(module, crops):
    """crops: [B, 112, 112] uint8 or float 0..1 -> [B, 7, 2] points in 0..1."""
    x = torch.as_tensor(crops)
    if x.dtype == torch.uint8:
        x = x.float() / 255
    return as_points(module(x.reshape(-1, 1, SIDE, SIDE).float()))
