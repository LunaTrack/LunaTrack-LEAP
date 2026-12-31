"""The base model survives conversion and export unchanged. Skipped without the base model."""

import argparse

import numpy as np
import onnx
import pytest
import torch

from leap_ft.base import BASE_SHA256, INPUT_NAME, OUTPUT_NAME, SIDE, base_path, load_torch, sha256
from leap_ft.export import export, release_version
from leap_ft.roundtrip import TOLERANCE, roundtrip

pytestmark = pytest.mark.skipif(
    not base_path().exists() or sha256(base_path()) != BASE_SHA256,
    reason="base pfld-sim.onnx not found (set LEAP_BASE_MODEL or put it in models/)",
)


def eye_like(n=16, seed=0):
    """Smooth blobs: closer to real crops than plain noise, with no real eye in them."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:SIDE, 0:SIDE]
    out = []
    for _ in range(n):
        cx, cy, r = rng.uniform(30, 82), rng.uniform(30, 82), rng.uniform(6, 20)
        img = 200 - 160 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r**2))
        out.append(np.clip(img + rng.normal(0, 8, img.shape), 0, 255).astype(np.uint8))
    return np.stack(out)


def test_roundtrip_matches_base(tmp_path):
    crops = np.concatenate([eye_like(), np.random.default_rng(1).integers(0, 256, (8, SIDE, SIDE), dtype=np.uint8)])
    torch_diff, export_diff = roundtrip(tmp_path / "rt.onnx", crops)
    assert torch_diff < TOLERANCE
    assert export_diff < TOLERANCE


def test_export_keeps_contract(tmp_path):
    roundtrip(tmp_path / "rt.onnx", eye_like(2))
    model = onnx.load(tmp_path / "rt.onnx")
    shape = lambda v: [d.dim_value for d in v.type.tensor_type.shape.dim]  # noqa: E731
    assert [(i.name, shape(i)) for i in model.graph.input] == [(INPUT_NAME, [1, 1, SIDE, SIDE])]
    assert [(o.name, shape(o)) for o in model.graph.output] == [(OUTPUT_NAME, [1, 14])]
    meta = {p.key: p.value for p in model.metadata_props}
    assert meta["license"] == "BSDL-1.0"
    assert BASE_SHA256 in meta["modified_from"]
    assert "version" not in meta


def test_release_carries_its_version(tmp_path):
    export(load_torch(), tmp_path / "release.onnx", release="1.2.0")
    meta = {p.key: p.value for p in onnx.load(tmp_path / "release.onnx").metadata_props}
    assert (meta["name"], meta["version"]) == ("LunaTrack-LEAP", "1.2.0")
    assert meta["license"] == "BSDL-1.0"


def test_release_version_is_one_the_app_can_compare():
    assert release_version("1.2.0") == "1.2.0"
    assert release_version("1.2.0-beta.1") == "1.2.0-beta.1"
    for text in ("v1.2.0", "1.2", "latest", "1.2.0\n", ""):
        with pytest.raises(argparse.ArgumentTypeError):
            release_version(text)


def test_trains_in_batches():
    module = load_torch().train()
    out = module(torch.rand(4, 1, SIDE, SIDE))
    assert out.shape == (4, 14)
    out.sum().backward()
    params = list(module.parameters())
    assert params and all(p.grad is not None for p in params)
