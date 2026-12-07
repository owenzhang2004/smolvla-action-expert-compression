#!/bin/bash
#SBATCH --job-name=aec-eval
#SBATCH --account=csci_ga_3033-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x-%j.out

# Closed-loop episodes for one arm (scripts/run_eval.py). Same container, overlay and EGL setup as
# slurm/smoke_test.sbatch, which passed on Dec 5. Submit from the repository root:
#
#   SIF=/share/apps/images/cuda12.6.2-cudnn9.5.0-devel-ubuntu24.04.1.sif
#   sbatch --export=ALL,SIF=$SIF,EVAL_ARGS="--arm r0 --suite libero_spatial --tasks stage1" slurm/eval.sbatch
#
# Resubmitting the same command continues where the episode file stops. Outputs go to scratch
# (/scratch/$USER/aec/eval/<arm>/<suite>.jsonl); nothing is committed by this job (CLAUDE.md rule 7).

set -euo pipefail

REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
OVERLAY="${OVERLAY:-/scratch/$USER/aec/env/aec.ext3}"
OUT="${OUT:-/scratch/$USER/aec/eval}"
RUNTIME="$(command -v apptainer || command -v singularity)"

if [[ -z "${SIF:-}" || ! -f "${SIF:-}" ]]; then
    echo "ERROR: set SIF to the same container image used by scripts/setup_env.sh." >&2
    exit 1
fi
if [[ -z "${EVAL_ARGS:-}" ]]; then
    echo "ERROR: set EVAL_ARGS, for example --arm r0 --suite libero_spatial --tasks stage1" >&2
    exit 1
fi

cd "$REPO_DIR"
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
    echo "ERROR: tracked files differ from the commit; results would not be reproducible." >&2
    exit 1
fi
export AEC_GIT_SHA="$(git rev-parse HEAD)"
echo "commit $AEC_GIT_SHA  node $(hostname)  out $OUT  args $EVAL_ARGS"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# As in smoke_test.sbatch: clear Jupyter's conda variables, render through NVIDIA's EGL, caches on scratch.
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV
for v in $(env | grep -oE '^(CONDA[A-Z_]*|_CE_[A-Z_]*)=' || true); do unset "${v%=}"; done
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export __EGL_VENDOR_LIBRARY_FILENAMES="$REPO_DIR/env/egl_vendor_nvidia.json"
export HF_HOME="/scratch/$USER/hf"

"$RUNTIME" exec --nv --overlay "$OVERLAY:ro" "$SIF" /bin/bash -c "
    source /ext3/env.sh
    yes N | python scripts/run_eval.py --out '$OUT' $EVAL_ARGS
"
