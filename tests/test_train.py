import cv2
import numpy as np
import torch

from leap_ft import train


class NoGeometry:
    """A generator that always flips and changes nothing else."""

    def random(self):
        return 0.0

    def uniform(self, lo, hi, size=None):
        mid = {(-8, 8): 0.0, (0.95, 1.05): 1.0, (0.75, 1.3): 1.0, (-0.12, 0.12): 0.0, (0.75, 1.35): 1.0, (0, 0.03): 0.0}
        v = mid.get((lo, hi), (lo + hi) / 2)
        return np.full(size, v) if size else v

    def normal(self, mu, sd, shape):
        return np.zeros(shape)

    def standard_normal(self, shape, dtype=np.float64):
        return np.zeros(shape, dtype)


def test_flip_mirrors_points_and_keeps_image_order():
    img = np.zeros((224, 224), np.uint8)
    img[100:110, 20:30] = 255
    pts = np.array([[0.1, 0.5], [0.3, 0.3], [0.6, 0.3], [0.9, 0.5], [0.6, 0.7], [0.3, 0.7], [0.11, 0.47]])
    w = np.arange(7, dtype=np.float32)
    x, p, ww = train.augment(img, pts, w, NoGeometry())

    # The bright square moved to the right edge, and point 6 followed it.
    ys, xs = np.nonzero(x > 128)
    assert xs.min() >= 194 and abs(p[6, 0] - 0.89) < 1e-6
    # Point 0 is still the image-left corner (the old point 3, mirrored).
    assert np.allclose(p[0], [0.1, 0.5]) and np.allclose(p[3], [0.9, 0.5])
    assert p[1, 0] < p[2, 0] and p[5, 0] < p[4, 0]
    assert list(ww) == [3, 2, 1, 0, 5, 4, 6]


def test_unaugment_undoes_augment():
    import torch

    rng = np.random.default_rng(1)
    img = np.zeros((224, 224), np.uint8)
    pts = rng.uniform(0.2, 0.8, (7, 2))
    w = np.ones(7, np.float32)
    for _ in range(20):
        _, p, _, back = train.augment(img, pts, w, rng, info=True)
        q = train.unaugment(torch.tensor(p[None], dtype=torch.float64), [back])[0].numpy()
        assert np.allclose(q, pts, atol=1e-6)


def test_frame_source_matches_crop_source():
    # Cutting the moved crop from the frame = moving the crop, where the crop has pixels.
    from leap_ft.recording import crop_affine, recrop

    rng = np.random.default_rng(3)
    frame = cv2.GaussianBlur(rng.integers(0, 255, (224, 224)).astype(np.uint8), (0, 0), 3)
    to_frame = crop_affine({"centerX": 112.0, "centerY": 112.0, "width": 200.0, "height": 180.0, "angleDeg": 90.0})
    crop = recrop(frame, to_frame)
    pts, w = rng.random((7, 2)), np.ones(7, np.float32)
    old = dict(train.AUG)
    train.AUG.update({"shift_x": 4, "shift_y": 4, "scale": (0.98, 1.02), "rot": 3})
    try:
        for seed in range(20):
            a = train.augment(crop, pts, w, np.random.default_rng(seed), info=True)
            b = train.augment(crop, pts, w, np.random.default_rng(seed), info=True, frame=frame, to_frame=to_frame)
            assert np.allclose(a[1], b[1]) and a[3][0] == b[3][0] and np.allclose(a[3][1], b[3][1])
            assert np.median(np.abs(a[0][20:-20, 20:-20] - b[0][20:-20, 20:-20])) < 1.0
    finally:
        train.AUG.clear()
        train.AUG.update(old)


def test_hand_only_leaves_only_hand_labels(tmp_path, monkeypatch):
    import json

    from leap_ft import train
    from leap_ft.labels import corrections

    n = 4
    rec = tmp_path / "r"
    rec.mkdir()
    np.save(rec / "crops.npy", np.zeros((n, 224, 224), np.uint8))
    np.savez(rec / "labels.npz", points=np.full((n, 7, 2), 0.5, np.float32), weight=np.ones((n, 7), np.float32))
    hand = [[0.1, 0.1]] * 6 + [None]
    (rec / "corrections.json").write_text(json.dumps({"2": {"status": "accepted", "points": hand}}))
    monkeypatch.setattr(train, "DATA", tmp_path)
    monkeypatch.setattr(corrections, "DATA", tmp_path)

    _, p, w = train.load(["r"], hand=True, hand_only={"r": [1, 2, 4, 5]})
    assert (w[[0, 1, 3]][:, [1, 2, 4, 5]] == 0).all()
    assert (w[[0, 1, 3]][:, [0, 3, 6]] == 1).all()
    assert (w[2, :6] == corrections.REVIEWED_WEIGHT).all() and w[2, 6] == 0
    assert np.allclose(p[2, 1], 0.1)
    assert train.parse_hand_only("r:1,2,4,5", ["r"]) == {"r": [1, 2, 4, 5]}


def test_pad_only_adds_pixels_around_the_crop():
    # With pad the same augmented crop sits in the middle, from a frame or from a wide crop.
    from leap_ft.recording import crop_affine, recrop

    frame = cv2.GaussianBlur(np.random.default_rng(3).integers(0, 255, (224, 224)).astype(np.uint8), (0, 0), 3)
    to_frame = crop_affine({"centerX": 100.0, "centerY": 112.0, "width": 160.0, "height": 130.0, "angleDeg": 80.0})
    wide = recrop(frame, to_frame, 28)
    crop = recrop(frame, to_frame)
    assert np.abs(wide[28:-28, 28:-28].astype(int) - crop).max() <= 1

    class Still(NoGeometry):
        """Turned 5 degrees, 1.05x, moved (7, -3) px; no photometric change, no noise."""

        def uniform(self, lo, hi, size=None):
            if (lo, hi) == (-8, 8):
                self.n = getattr(self, "n", 0) + 1
                return (5.0, 7.0, -3.0)[self.n - 1]
            return 1.05 if (lo, hi) == (0.95, 1.05) else super().uniform(lo, hi, size)

    pts, w = np.random.default_rng(1).random((7, 2)), np.ones(7, np.float32)
    plain, p0, _ = train.augment(crop, pts, w, Still(), frame=frame, to_frame=to_frame)
    for img, src in ((crop, {"frame": frame, "to_frame": to_frame}), (wide, {})):
        x, p, _ = train.augment(img, pts, w, Still(), pad=28, **src)
        assert x.shape == (280, 280) and np.allclose(p, p0)
        assert np.median(np.abs(x[28:-28, 28:-28] - plain)) < 1.0 and np.abs(x[48:-48, 48:-48] - plain[20:-20, 20:-20]).max() < 6


def test_blink_labels_survive_the_jump_limit(tmp_path, monkeypatch):
    n = 9
    rec = tmp_path / "r"
    rec.mkdir()
    np.save(rec / "crops.npy", np.zeros((n, 224, 224), np.uint8))
    np.savez(rec / "labels.npz", points=np.full((n, 7, 2), 0.5, np.float32), weight=np.ones((n, 7), np.float32))
    eye = np.array([[0.1, 0.5], [0.3, 0.3], [0.6, 0.3], [0.9, 0.5], [0.6, 0.7], [0.3, 0.7], [0.5, 0.5]], np.float32)
    pts = np.repeat(eye[None], n, 0)
    pts[4, [1, 2, 4, 5], 1] = 0.5  # shut for one frame
    jump = np.zeros((n, 7), np.float32)
    jump[4, [1, 2, 4, 5]] = 40
    jump[6, 1] = 40  # a glitch on an open eye
    spread = np.ones((n, 7), np.float32)
    spread[4] = 5
    np.savez(rec / "pseudo.npz", points=pts, spread=spread, jump=jump)
    monkeypatch.setattr(train, "DATA", tmp_path)

    zero = [0, 0, 0, 0, 0, 0, 1]
    rule = (0.5, 3, 3, [0, 1, 2, 3, 4, 5])
    _, _, w = train.load(["r"], auto_weights=zero, pseudo=rule)
    assert (w[4, :6] == 0).all() and w[6, 1] == 0 and (w[0, :6] == 0.5).all()
    _, p, w = train.load(["r"], auto_weights=zero, pseudo=rule, closing=(6, 5.0))
    assert (w[4, :6] == 5).all() and np.allclose(p[4, 1, 1], 0.5) and w[4, 6] == 1
    assert w[6, 1] == 0 and (w[0, :6] == 0.5).all()


def test_an_interrupted_run_goes_on_as_it_would_have(tmp_path):
    def parts():
        torch.manual_seed(0)
        m = torch.nn.Linear(3, 2)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: 1 / (k + 1))
        return {"module": m, "opt": opt, "sched": sched, "scaler": torch.amp.GradScaler("cuda", enabled=False)}

    def epoch(q, rng):
        for _ in range(3):
            q["opt"].zero_grad()
            q["module"](torch.tensor(rng.standard_normal((4, 3)), dtype=torch.float32)).square().sum().backward()
            q["opt"].step()
            q["sched"].step()

    a, rng = parts(), np.random.default_rng(1)
    epoch(a, rng)
    train.save_state(tmp_path / "state.pt", 0, 1.5, {"epochs": [1]}, rng, None, **a)
    epoch(a, rng)

    b, rng = parts(), np.random.default_rng(9)
    assert train.load_state(tmp_path / "state.pt", rng, torch.device("cpu"), **b) == (0, 1.5, {"epochs": [1]}, None)
    epoch(b, rng)
    assert torch.equal(a["module"].weight, b["module"].weight)


def test_a_batch_waits_for_memory():
    calls = []

    def make(x):
        calls.append(x)
        if len(calls) < 3:
            raise MemoryError
        return x

    assert train.patient(make, 7, wait=0) == 7 and len(calls) == 3


def test_a_pupil_far_inside_takes_the_teachers_label(tmp_path, monkeypatch):
    # Frames: 0-3 ahead, 4 far inside, 5 far inside but the teachers disagree, 6 far inside in
    # a closing eye, 7 far inside without an automatic label.
    eye = np.array([[0.1, 0.5], [0.35, 0.3], [0.65, 0.3], [0.9, 0.5], [0.65, 0.7], [0.35, 0.7], [0.5, 0.45]], np.float32)
    teacher = np.repeat(eye[None], 8, 0)
    teacher[4:, 6, 0] = 0.2
    teacher[6, [1, 2], 1], teacher[6, [4, 5], 1] = 0.48, 0.52
    spread = np.zeros((8, 7), np.float32)
    spread[5, 6] = 9
    auto = np.repeat(eye[None], 8, 0)
    weight = np.ones((8, 7), np.float32)
    weight[7, 6] = 0
    d = tmp_path / "a"
    d.mkdir()
    np.save(d / "crops.npy", np.zeros((8, 224, 224), np.uint8))
    np.save(d / "times.npy", np.arange(8))
    np.savez(d / "labels.npz", points=auto, weight=weight)
    np.savez(d / "pseudo.npz", points=teacher, spread=spread, jump=np.zeros((8, 7), np.float32))
    monkeypatch.setattr(train, "DATA", tmp_path)

    how = dict(pseudo=(0.5, 3.0, 3.0, [0, 1, 2, 3, 4, 5]))
    _, p, w = train.load(["a"], **how)
    np.testing.assert_allclose(p[:, 6, 0], 0.5)
    _, p, w = train.load(["a"], **how, inner_pupil=0.25)
    np.testing.assert_allclose(p[[0, 1, 2, 3, 6], 6, 0], 0.5)
    np.testing.assert_allclose(p[[4, 7], 6, 0], 0.2)
    assert w[:, 6].tolist() == [1, 1, 1, 1, 1, 0, 1, 1]

    # 4, 5 and 7 come three times: twice more than the epoch's own once.
    assert sorted(train.inner_repeats(["a", "a"], "pseudo", 0.25, 3)) == [4, 4, 5, 5, 7, 7, 12, 12, 13, 13, 15, 15]


def test_the_pupil_comes_from_agreeing_teachers_on_open_eyes(tmp_path, monkeypatch):
    # Frames: 0-3 plain, 4 the teachers 9 px apart, 5 one is unsure, 6 a closing eye, 7 without
    # an automatic label, 8 corrected by hand.
    import json

    from leap_ft.labels import corrections

    eye = np.array([[0.1, 0.5], [0.35, 0.3], [0.65, 0.3], [0.9, 0.5], [0.65, 0.7], [0.35, 0.7], [0.5, 0.45]], np.float32)
    a = np.repeat(eye[None], 9, 0)
    a[6, [1, 2], 1], a[6, [4, 5], 1] = 0.48, 0.52
    b = a.copy()
    b[:, 6, 0] += 2 / 224
    b[4, 6, 0] += 7 / 224
    spread = np.ones((9, 7), np.float32)
    auto, weight = np.repeat(eye[None], 9, 0), np.ones((9, 7), np.float32)
    auto[:, 6] = 0.9
    weight[7, 6] = 0
    d = tmp_path / "a"
    d.mkdir()
    np.save(d / "crops.npy", np.zeros((9, 224, 224), np.uint8))
    np.savez(d / "labels.npz", points=auto, weight=weight)
    np.savez(d / "t1.npz", points=a, spread=spread, jump=spread)
    spread = spread.copy()
    spread[5, 6] = 8
    np.savez(d / "t2.npz", points=b, spread=spread, jump=spread)
    (d / "corrections.json").write_text(json.dumps({"8": {"status": "accepted", "points": [[0.2, 0.2]] * 7}}))
    monkeypatch.setattr(train, "DATA", tmp_path)
    monkeypatch.setattr(corrections, "DATA", tmp_path)

    _, p, w = train.load(["a"], hand=True, auto_weights=[0] * 6 + [1], pupil_files=["t1", "t2"])
    assert w[:, 6].tolist() == [1, 1, 1, 1, 0, 0, 0, 1, corrections.REVIEWED_WEIGHT] and not w[:8, :6].any()
    np.testing.assert_allclose(p[[0, 1, 2, 3, 7], 6], [[0.5 + 1 / 224, 0.45]] * 5, atol=1e-6)
    np.testing.assert_allclose(p[8, 6], 0.2)


def test_an_earlier_teachers_outline_counts_with_glasses_only():
    from leap_ft.teacher import worn_weights

    w = np.full((4, 7), 0.5, np.float32)
    w[2] = 2  # a hand label
    clear, worn = worn_weights(w, np.array([2]), np.array([True, False, False, True]))
    assert clear[:, 0].tolist() == [0, 0, 2, 0] and worn[:, 0].tolist() == [0.5, 0, 2, 0.5]
    assert (clear[:, 6] == w[:, 6]).all() and (worn[:, 6] == w[:, 6]).all() and (w[0] == 0.5).all()


def test_teacher_views_wear_glasses_at_the_share_asked_for(monkeypatch):
    from leap_ft import teacher

    seen = []
    plain = train.augment
    monkeypatch.setattr(train, "augment", lambda *a, **k: seen.append(k["worn"]) or plain(*a, **k))
    img, pts = np.random.default_rng(0).integers(0, 255, (1, 224, 224), np.uint8), np.full((1, 7, 2), 0.5)
    clear, worn = np.zeros((1, 7), np.float32), np.ones((1, 7), np.float32)
    x, _, w = teacher.views(img, pts, clear, [0] * 200, np.random.default_rng(1), glasses=0.3, worn_weight=worn)
    assert 40 < sum(seen) < 80 and w[:, 0].tolist() == [float(s) for s in seen] and 0 <= x.min() and x.max() <= 1
    seen.clear()
    teacher.views(img, pts, clear, [0] * 20, np.random.default_rng(1), worn_weight=worn)
    assert not any(seen)


def test_extra_recordings_may_not_be_tests(tmp_path, monkeypatch):
    import pytest

    monkeypatch.setattr(train, "DATA", tmp_path)
    (tmp_path / "g").mkdir()
    np.save(tmp_path / "g" / "times.npy", np.arange(3))
    s = {"train": ["a"], "test_recording": ["b"], "test_session": ["c"], "glasses": ["d"]}
    assert train.extra_names("", s) == [] and train.extra_names("g", s) == ["g"]
    for name in "abcd":
        with pytest.raises(SystemExit):
            train.extra_names(f"g,{name}", s)
