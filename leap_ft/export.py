"""Exports a (fine-tuned) LEAP module to ONNX with the base model's exact contract.

The app imports the file as an "ETVR LEAP" model and checks shapes only, so the export
keeps a fixed [1, 1, 112, 112] input, a [1, 14] output, the base's I/O names and opset.
Every export carries metadata saying it is a modified version of EyeTrackVR's LEAP under
the Babble Software Distribution License 1.0 (its §4(b) and §10(c)(3): modified files
must say so).

A model that gets released also carries its name and version (--release). The app reads them
to tell whether a newer release is out, so the version must be that of the release's tag.

Usage: python -m leap_ft.export CHECKPOINT.pt OUT.onnx [--note TEXT] [--level] [--release X.Y.Z]
       (CHECKPOINT: a state_dict for the base module, from training; one trained with --level
       is exported with its levelling, --level adds it to one that was not)
"""

import argparse
import re
import sys

import numpy as np
import onnx
import onnxruntime as ort
import torch

from leap_ft.base import BASE_SHA256, INPUT_NAME, OPSET, OUTPUT_NAME, SIDE, levelled, load_run

LICENSE_NOTE = (
    "Modified version of EyeTrackVR's LEAP model (pfld-sim.onnx, SHA-256 "
    f"{BASE_SHA256}). Licensed under the Babble Software Distribution License 1.0 only; "
    "not for use with any hardware that is sold. See LICENSE and NOTICE."
)


# The app looks for this exact name before it reads the version.
RELEASE_NAME = "LunaTrack-LEAP"


def release_version(text):
    """A version the app can compare: 1.2.0 or 1.2.0-beta.1, without the tag's "v"."""
    if not re.fullmatch(r"\d+\.\d+\.\d+(-[0-9A-Za-z.-]+)?", text, re.ASCII):
        raise argparse.ArgumentTypeError(f"{text!r} is not a version such as 1.2.0")
    return text


def export(module, out_path, note="", release=None):
    """Writes the module as ONNX, checks it against PyTorch, returns the max difference.

    `release` is the version of a model that gets released; others carry none."""
    module = module.eval()
    dummy = torch.zeros(1, 1, SIDE, SIDE)
    torch.onnx.export(
        module,
        dummy,
        out_path,
        input_names=[INPUT_NAME],
        output_names=[OUTPUT_NAME],
        opset_version=OPSET,
        dynamo=False,
    )

    model = restore_batch_one(onnx.load(out_path))
    meta = {"license": "BSDL-1.0", "modified_from": LICENSE_NOTE}
    if note:
        meta["modification"] = note
    if release:
        meta |= {"name": RELEASE_NAME, "version": release}
    onnx.helper.set_model_props(model, meta)
    onnx.save(model, out_path)

    return check_export(module, out_path)


def restore_batch_one(model):
    """Undoes base.load_onnx's training patch: reshapes back to batch 1 (the exported
    ones still say 0, "keep the batch"), so shape inference gives the base's [1, 14]."""
    from onnx import numpy_helper

    inits = {t.name: t for t in model.graph.initializer}
    consts = {n.output[0]: n for n in model.graph.node if n.op_type == "Constant"}
    # The exporter shares equal shape constants through Identity nodes.
    identities = {n.output[0]: n.input[0] for n in model.graph.node if n.op_type == "Identity"}
    for node in model.graph.node:
        if node.op_type != "Reshape":
            continue
        name = node.input[1]
        while name in identities:
            name = identities[name]
        tensor = inits[name] if name in inits else consts[name].attribute[0].t
        shape = numpy_helper.to_array(tensor).copy()
        if shape[0] == 0:
            shape[0] = 1
            tensor.CopyFrom(numpy_helper.from_array(shape, tensor.name))

    del model.graph.value_info[:]
    for out in model.graph.output:
        out.type.tensor_type.shape.dim[0].dim_value = 1
    return onnx.shape_inference.infer_shapes(model, strict_mode=True)


@torch.no_grad()
def check_export(module, onnx_path, crops=None, runs=8):
    """Max |ONNX - PyTorch| over `crops` ([N, 112, 112] uint8), or random images."""
    if crops is None:
        crops = np.random.default_rng(0).integers(0, 256, (runs, SIDE, SIDE), dtype=np.uint8)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    worst = 0.0
    for crop in crops:
        x = (crop.astype(np.float32) / 255)[None, None]
        want = module(torch.from_numpy(x)).numpy()
        got = session.run(None, {INPUT_NAME: x})[0]
        worst = max(worst, float(np.abs(got - want).max()))
    return worst


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("checkpoint")
    ap.add_argument("out")
    ap.add_argument("--note", default="", help="what was changed, stored in the ONNX metadata")
    ap.add_argument("--base", help="base pfld-sim.onnx (default: $LEAP_BASE_MODEL or models/pfld-sim.onnx)")
    ap.add_argument("--level", action="store_true", help="put the brightness levelling (base.level) in front of a model trained without it")
    ap.add_argument("--release", type=release_version, metavar="X.Y.Z", help="version of the release this model is for, the same as its tag without the v")
    args = ap.parse_args()

    module = load_run(args.checkpoint, args.base)
    if args.level and not module._forward_pre_hooks:
        module = levelled(module)
    diff = export(module, args.out, args.note, args.release)
    print(f"{args.out}: max |ONNX - PyTorch| {diff:.1e}")
    return 0 if diff < 1e-4 else 1


if __name__ == "__main__":
    sys.exit(main())
