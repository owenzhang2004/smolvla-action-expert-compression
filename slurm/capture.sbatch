#!/bin/bash
#SBATCH --job-name=aec-capture
#SBATCH --account=csci_ga_3033-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%x-%j.out

# Second moments of the expert MLP inputs on the calibration set (scripts/capture_activations.py),
# for GPTQ and whitened SVD. A few minutes on one A100. Submit from the repository root:
#
#   sbatch --export=ALL,SIF=$SIF slurm/capture.sbatch
#
# Writes /scratch/$USER/aec/calibration/moments.pt and .json (scratch only; CLAUDE.md rule 7).

set -euo pipefail

REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
OVERLAY="${OVERLAY:-/scratch/$USER/aec/env/aec.ext3}"
OUT="${OUT:-/scratch/$USER/aec/calibration/moments.pt}"
RUNTIME="$(command -v apptainer || command -v singularity)"

if [[ -z "${SIF:-}" || ! -f "${SIF:-}" ]]; then
    echo "ERROR: set SIF to the same container image used by scripts/setup_env.sh." >&2
    exit 1
fi
cd "$REPO_DIR"
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
    echo "ERROR: tracked files differ from the commit; results would not be reproducible." >&2
    exit 1
fi
export AEC_GIT_SHA="$(git rev-parse HEAD)"
echo "commit $AEC_GIT_SHA  node $(hostname)  out $OUT"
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
    python scripts/capture_activations.py --out '$OUT' ${CAPTURE_ARGS:-}
"
