import json

import cv2
import numpy as np
import torch

from leap_ft import base, train
from leap_ft.build_dataset import mirrored_crop
from leap_ft.glasses import glasses
from leap_ft.recording import crop_affine, recrop

EYE = np.array([[30, 120], [70, 80], [130, 80], [190, 115], [140, 150], [80, 155], [95, 110]], float)


def picture(seed=0):
    x = cv2.GaussianBlur(np.random.default_rng(seed).integers(60, 255, (224, 224)).astype(np.uint8), (0, 0), 4)
    cv2.circle(x, (95, 110), 22, 8, -1)
    return x


def test_glasses_keep_the_format_and_change_the_picture():
    img, rng = picture(), np.random.default_rng(1)
    before = img.copy()
    changed = 0
    for w in (np.ones(7), np.r_[np.zeros(6), 1]):  # with and without outline labels
        for _ in range(40):
            out = glasses(img, EYE, w, rng)
            assert out.shape == img.shape and out.dtype == np.uint8
            changed += np.abs(out.astype(int) - img).mean() > 1
    assert changed > 60 and np.array_equal(img, before)
    assert glasses(np.pad(img, 28), EYE + 28, np.ones(7), rng).shape == (280, 280)

    # A shut eye, a nan pupil and points outside the crop are all fine.
    shut = EYE.copy()
    shut[[4, 5], 1] = shut[[1, 2], 1] + 2
    shut[6] = np.nan
    for _ in range(40):
        glasses(img, shut + [120, 0], np.r_[np.ones(6), 0], rng)


def test_a_pupil_stays_visible():
    from leap_ft.glasses import MIN_CONTRAST, draw, pupil_contrast

    img, rng = picture(), np.random.default_rng(2)
    assert pupil_contrast(img, EYE[6]) > 60
    lost = sum(pupil_contrast(draw(img, EYE, np.ones(7), rng), EYE[6]) < MIN_CONTRAST for _ in range(400))
    kept = [pupil_contrast(glasses(img, EYE, np.ones(7), rng), EYE[6]) for _ in range(400)]
    assert lost > 0 and min(kept) >= MIN_CONTRAST

    # Half of the pupil under a reflection is still a pupil; one drowned in black is not.
    half = img.copy()
    half[:, 95:125] = 255
    assert pupil_contrast(half, EYE[6]) > MIN_CONTRAST
    drowned = img.copy()
    cv2.circle(drowned, (95, 110), 60, 8, -1)
    assert pupil_contrast(drowned, EYE[6]) < MIN_CONTRAST
    assert pupil_contrast(img, np.array([-90.0, 40])) == 0


def test_a_dark_corner_darkens_one_end_of_the_eye_only():
    from leap_ft.glasses import dark_corner

    flat, rng = np.full((224, 224), 200, np.float32), np.random.default_rng(4)
    ends = []
    for _ in range(60):
        x = dark_corner(flat, EYE[:6], rng)
        inner, outer = x[114:122, 32:40].mean(), x[112:118, 180:188].mean()
        assert min(inner, outer) < 150 < 180 < max(inner, outer)
        ends.append(outer < inner)
    assert 0.55 < np.mean(ends) < 0.95


def test_glasses_do_not_touch_labels_or_runs_without_them(monkeypatch):
    img, w = picture(), np.ones(7, np.float32)
    monkeypatch.setattr(train, "GLASSES", 0.0)
    x0, p0, _ = train.augment(img, EYE / 224, w, np.random.default_rng(5))
    monkeypatch.setattr(train, "GLASSES", 1.0)
    x1, p1, _ = train.augment(img, EYE / 224, w, np.random.default_rng(5))
    assert np.array_equal(p0, p1) and x0.shape == x1.shape and np.abs(x0 - x1).mean() > 1


def test_levelling_undoes_a_darker_frame_and_ignores_reflections():
    x = torch.from_numpy(cv2.resize(picture(), (112, 112)).astype(np.float32) / 255)[None, None]
    y = base.level(x)
    assert abs(float(y.flatten().quantile(base.LEVEL_SHARE)) - base.LEVEL_TO) < 0.01
    assert torch.allclose(base.level(x * 0.3), y, atol=1e-5)

    lit = (x * 0.3).clone()
    lit[..., 5:20, 80:100] = 1  # 2.4 % of the picture white
    assert (base.level(lit) - y)[..., 30:, :].abs().median() < 0.05

    black = base.level(torch.full((2, 1, 112, 112), 0.004))
    assert torch.isfinite(black).all() and black.max() < 0.004 * base.LEVEL_MAX_GAIN + 1e-6


def test_a_levelled_run_is_loaded_and_exported_levelled(tmp_path):
    from leap_ft.export import export

    torch.save(base.load_torch().state_dict(), tmp_path / "last.pt")
    x = torch.rand(3, 1, 112, 112) * 0.3
    plain = base.load_run(tmp_path / "last.pt")(x)
    (tmp_path / "log.json").write_text(json.dumps({"args": {"level": True}}))
    module = base.load_run(tmp_path / "last.pt")
    with torch.no_grad():
        got = module(x)
        assert torch.allclose(got, base.load_torch()(base.level(x)), atol=1e-6) and not torch.allclose(got, plain, atol=1e-3)
    assert export(module, tmp_path / "m.onnx") < 1e-4


def test_the_right_eye_is_the_mirror_image():
    frame = picture(3)
    crop = {"centerX": 90.0, "centerY": 120.0, "width": 170.0, "height": 140.0, "angleDeg": 25.0}
    a = recrop(frame, crop_affine(crop))[:, ::-1]
    b = recrop(frame[:, ::-1], crop_affine(mirrored_crop(crop)))
    assert np.abs(a.astype(int) - b)[8:-8, 8:-8].max() <= 2


def test_a_right_eye_is_built_mirrored_from_the_same_recording(tmp_path, monkeypatch):
    import struct

    from leap_ft import build_dataset

    crop = {"centerX": 100.0, "centerY": 115.0, "width": 160.0, "height": 150.0, "angleDeg": 15.0}
    header = json.dumps({"crops": [crop, crop | {"angleDeg": -20.0}], "startedUnixMs": 1}).encode()
    left, right = picture(1), picture(2)
    data = b"LTREC\0\0\x01" + struct.pack("<I", len(header)) + header
    for t in range(3):
        for stream, frame in enumerate((left, right)):
            data += b"\x01" + struct.pack("<BQ", stream, t) + frame.tobytes()
    (tmp_path / "r.ltrec").write_bytes(data)
    monkeypatch.setattr(build_dataset, "DATA", tmp_path / "data")
    monkeypatch.setattr(build_dataset, "recordings_dir", lambda: tmp_path)
    monkeypatch.setattr(build_dataset, "splits", lambda: {})

    for name, frame in (("r", left), ("r-R", right[:, ::-1])):
        assert build_dataset.build(name, 0)
        d = tmp_path / "data" / name
        meta = json.loads((d / "meta.json").read_text())
        assert np.array_equal(np.load(d / "frames.npy")[0], frame) and meta["mirrored"] == name.endswith("-R")
        again = recrop(frame, crop_affine(meta["crop"]))
        assert np.abs(np.load(d / "crops.npy")[2].astype(int) - again)[8:-8, 8:-8].max() <= 2
