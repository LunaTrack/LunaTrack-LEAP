# The training of LunaTrack-LEAP: four teachers, then the model. The settings are the ones used.
# Needs the labels of README's step 1 and 2, the synthetic set data/$SYNTH, an NVIDIA card with
# 8 GB, and PYTHON with a CUDA build of PyTorch.
#
# Usage: SYNTH=NAME EXTRA=REC,REC-R bash train.sh
#   SYNTH    the synthetic set; VISIBLE_SYNTH: the same with lids on the visible edge of the eye
#   EXTRA    recordings that no teacher but the last one learns from, both eyes
set -e
cd "$(dirname "$0")"
export PYTHONPATH=. PYTHONUTF8=1
PYTHON=${PYTHON:-python}
: "${SYNTH:?}" "${EXTRA:?}"
VISIBLE_SYNTH=${VISIBLE_SYNTH:-$SYNTH}
W=0.4,0.4,0.4,1,0.4,0.4,1

teacher() { $PYTHON -m leap_ft.teacher --norm-lids --along 0.3 --steps 8000 "$@"; }
pseudo() { $PYTHON -m leap_ft.teacher pseudo "$1"; $PYTHON -m leap_ft.teacher pseudo "$1" ${EXTRA//,/ }; }

# visible: its outline is the visible edge of the eye, which closes smoothly. It learned from
# hand labels drawn on that edge; the other teachers' follow the lash lines.
teacher --name visible --margin 0 --synth "$VISIBLE_SYNTH" --synth-weights 0,0.4,0.4,1,0.4,0.4,1
pseudo visible

# lash1, lash2: outlines on the lash lines, the second one sees beyond the crop. (visible and
# lash1 were trained on earlier versions of the synthetic set.)
teacher --name lash1 --margin 0 --norm-shoulders --synth "$SYNTH" --synth-weights $W
pseudo lash1
teacher --name lash2 --norm-shoulders --synth "$SYNTH" --synth-weights $W
pseudo lash2

# lash3: the pupil from the two before where they agree, and views through glasses.
teacher --name lash3 --norm-shoulders --synth "$SYNTH" --synth-weights $W --extra "$EXTRA" \
  --pupil-files pseudo_lash2,pseudo_lash1 --glasses 0.3 --worn-file pseudo_lash2
pseudo lash3

# On closing eyes its outline moves to the visible edge.
$PYTHON -m leap_ft.taper --out pseudo_lash3t pseudo_lash3 pseudo_visible
$PYTHON -m leap_ft.taper --out pseudo_lash3t pseudo_lash3 pseudo_visible ${EXTRA//,/ }

# The model: runs/leap/last.pt is the one to export.
$PYTHON -m leap_ft.train --name leap --device cuda --amp fp16 --epochs 48 --batch 256 --lr 2e-4 \
  --select pupil --aug wide --source frames --glasses 0.3 --level \
  --train-on-hand --hand-per-batch 16 --norm-lids --norm-shoulders --along 0.3 \
  --auto-weights 0,0,0,0,0,0,1 --synth "$SYNTH" --synth-share 0.5 --synth-weights $W \
  --pseudo 0.5 --pseudo-file pseudo_lash3t --pseudo-spread 3 --closing-spread 8 --closing-weight 5 \
  --pupil-files pseudo_lash3,pseudo_lash2 --inner-repeat 0.21,3 \
  --unsup 0.5 --unsup-batch 64 --extra "$EXTRA" --resume
