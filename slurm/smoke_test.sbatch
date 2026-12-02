#!/bin/bash
#SBATCH --job-name=aec-smoke
#SBATCH --account=csci_ga_3033-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%x-%j.out

# One headless LIBERO episode with the pinned checkpoint (HANDOFF task 1).
# UNTESTED DRAFT (Dec 2). Submit from the repository root, after scripts/setup_env.sh:
#
#   sbatch --export=ALL,SIF=/share/apps/images/<cuda-image>.sif slurm/smoke_test.sbatch
#
# Outputs go to scratch. Nothing is committed by this job (CLAUDE.md rule 7): copy the numbers into
# results/LOG.md by hand.

set -euo pipefail

REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
OVERLAY="${OVERLAY:-/scratch/$USER/aec/env/aec.ext3}"
OUT="/scratch/$USER/aec/smoke/${SLURM_JOB_ID:-manual}"
RUNTIME="$(command -v apptainer || command -v singularity)"

if [[ -z "${SIF:-}" || ! -f "${SIF:-}" ]]; then
    echo "ERROR: set SIF to the same container image used by scripts/setup_env.sh." >&2
    exit 1
fi

mkdir -p "$OUT"
cd "$REPO_DIR"
echo "commit $(git rev-parse HEAD)  node $(hostname)  out $OUT"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# Headless rendering through EGL on the GPU; model and dataset caches on scratch, not in $HOME.
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export HF_HOME="/scratch/$USER/hf"

# `yes N` answers LIBERO's first-import question about a custom dataset path, if it asks one.
# No pipefail inside: the job's exit status must be Python's, not the status of `yes`.
# --nv exposes the GPU and its EGL driver; the overlay is read-only so jobs can share it.
"$RUNTIME" exec --nv --overlay "$OVERLAY:ro" "$SIF" /bin/bash -c "
    source /ext3/env.sh
    yes N | python scripts/smoke_test.py --out '$OUT' ${SMOKE_ARGS:-}
"

echo "Summary: $OUT/summary.json"
