# LunaTrack-LEAP

EyeTrackVR's LEAP eye model (`pfld-sim.onnx`), fine-tuned for the side-mounted infrared eye cameras of
LunaTrack, and the code that trains it. From such a camera the stock model loses the pupil when the eye
looks down or when lashes cover it. The fine-tuned model keeps LEAP's input and output exactly, so an app
that runs LEAP runs it unchanged.

**Licence:** Babble Software Distribution License 1.0 only (see `LICENSE` and `NOTICE`).
Non-commercial use only. Not for use with any hardware that is sold, offered for sale or
otherwise monetized. Not affiliated with EyeTrackVR.

## Use

In the LunaTrack app: **Settings > Tracking > Import model…** under **Eye tracking**, type **LEAP**. Then
calibrate the eyelids and the gaze again: its eyelid points follow other rules than ETVR LEAP's, so an old
calibration does not fit.

In other software:

- **Input** `input_1`, `[1, 1, 112, 112]`: a gray crop of one eye, 0..1. The model sets the brightness
  itself.
- **Output** `output_1`, `[1, 14]`: 7 points x, y in 0..1 of the crop. 0 is the eye corner on the left of
  the image, 1 and 2 the upper lid from left to right, 3 the right corner, 4 and 5 the lower lid from right to
  left, 6 the centre of the pupil.
- ONNX opset 17. One eye per run, not mirrored.

## Results

Median errors in pixels of a 224 x 224 crop, on hand-labelled frames from recordings that were not trained
on. Each point's constant offset in a recording is taken out first, because an app's calibration removes it.

| | ETVR LEAP | LunaTrack-LEAP |
|---|---|---|
| Test set 1 (119 frames): eyelids and corners | 4.2 | **2.4** |
| Test set 1: pupil | 2.3 | **1.3** |
| Test set 2 (41 frames): eyelids and corners | 16.2 | **2.4** |
| Test set 2: pupil | 6.8 | **2.9** |

Limits:

- **One person.** The camera images it learned from and the test frames show one person's eyes. How well it
  works on others has not been measured.
- **One camera position.** It is made for LunaTrack's cameras. With another camera, ETVR LEAP may be the
  better choice.
- **Little tested:** eyes behind glasses, and half-closed eyes.
- **The scores flatter it:** the test recordings are from days it was also trained on, and many versions were
  compared on the same test frames.

## Training data

About 19,500 camera frames, 138 of them labelled by hand, and 9,291 synthetic crops rendered with Blender and
MPFB. The other labels come from teacher models: DINOv2 ViT-S/14 (Apache 2.0), fine-tuned on the hand labels
and the synthetic crops, with first pupil labels from EllSeg-Gen. The images and labels are private and not
part of this repository.

## Setup

Needs [uv](https://docs.astral.sh/uv/) and Python 3.12 (x64).

```
uv sync --group dev
uv run pytest
```

The base model is not included. Get `pfld-sim.onnx` from EyeTrackVR's repository
(`eyetrackapp/assets/models/`) and put it at `models/pfld-sim.onnx`, or point `LEAP_BASE_MODEL` at it. Its
SHA-256 is checked (see `NOTICE`).

`uv run python -m leap_ft.roundtrip` converts the unchanged model to PyTorch and back and compares them.

## Training

**1. Crops and automatic labels** from recordings of the LunaTrack app, named in `data/splits.json`. `NAME` is
a recording's left eye, `NAME-R` its right eye:

```
{"camera": 0, "train": ["rec-1"], "test_recording": ["rec-2"], "test_session": ["rec-3"], "extra": ["rec-4", "rec-4-R"]}
```

```
uv run python -m leap_ft.build_dataset          # crops from the recordings ($LUNATRACK_RECORDINGS)
uv run python -m leap_ft.labels.leap            # base LEAP on every crop
uv run python -m leap_ft.labels.gen             # EllSeg-Gen's pupil ($ELLSEG_GEN_MODEL)
uv run python -m leap_ft.labels.build           # automatic labels
```

**2. Hand labels** for some frames of each recording, in `data/NAME/corrections.json`
(`leap_ft/labels/corrections.py` has the format). The lid points sit on the lash lines, point 0 on the inner
corner of the eye, point 3 where the white ends at the outer one, point 6 on the centre of the whole pupil, also
the part under a lid.

**3. A synthetic set** in `data/SET/`: `crops.npy` (uint8 `[N, 224, 224]`), `wide.npy` (the same with 28 px more on
every side), `points.npy` (`[N, 7, 2]`, 0..1 of the crop) and `weights.npy` (`[N, 7]`).

**4. Teachers and model.** DINOv2's code and weights are expected in `models/torch_hub` (`leap_ft/teacher.py`).

```
SYNTH=SET EXTRA=rec-4,rec-4-R bash train.sh
```

**5. Export:**

```
uv run python -m leap_ft.export runs/leap/last.pt LunaTrack-LEAP-X.Y.Z.onnx --note "what changed" --release X.Y.Z
```

The export has the base model's input, output and opset, and metadata naming it a modified version of LEAP
under BSDL 1.0. `--release` adds the name and version that the LunaTrack app compares with the newest release,
so tag the release `vX.Y.Z`.
