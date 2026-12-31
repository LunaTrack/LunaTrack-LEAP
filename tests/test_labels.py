import numpy as np

from leap_ft.labels import build


def test_smoothing_calms_jitter_but_does_not_lag():
    t = np.arange(60)
    still = np.stack([100 + 0.4 * (-1.0) ** t, 100 + 0 * t], 1)
    kept = np.ones(60, bool)
    assert np.abs(build.smooth(still, kept)[5:-5, 0] - 100).max() < 0.1

    # A 40 px saccade over 4 frames: the plain +-2 frame mean is up to 12 px behind or ahead.
    x = np.interp(t, [30, 34], [60, 100])
    moving = np.stack([x, 100 + 0 * t], 1)
    assert np.abs(build.smooth(moving, kept) - moving).max() <= build.SMOOTH_PX + 1e-9
    assert np.abs(build.rolling(moving, kept, 2, np.mean) - moving).max() > 5


def test_pseudo_labels_close_with_the_visible_eye():
    from leap_ft.taper import opening, taper

    def eye(half):
        return [[0.2, 0.5], [0.4, 0.5 - half], [0.6, 0.5 - half], [0.8, 0.5], [0.6, 0.5 + half], [0.4, 0.5 + half], [0.5, 0.5]]

    visible = np.array([eye(h) for h in [0.15] * 6 + [0.08, 0.05, 0.02, 0.0]], np.float32)
    lash = np.array([eye(h) for h in [0.2] * 6 + [0.11, 0.1, 0.1, 0.0]], np.float32)  # stops at half open
    out, share = taper(lash, visible)
    assert np.array_equal(out[:7], lash[:7]) and (share[:7] == 1).all()
    e = opening(out)
    assert (np.diff(e[6:]) < 0).all() and e[8] < opening(lash)[8] / 2
    assert np.array_equal(out[:, 6], lash[:, 6])

    shut = np.repeat(visible[-1:], 5, 0)
    assert np.array_equal(taper(lash[:5], shut)[0], lash[:5])
