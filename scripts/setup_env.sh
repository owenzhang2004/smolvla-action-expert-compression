#!/bin/bash
# Build the HPC environment: conda inside an Apptainer overlay, then the pinned LeRobot (with the
# SmolVLA and LIBERO extras) and this package. Follows NYU's "Apptainer with conda" guide.
#
# UNTESTED DRAFT (Dec 2): written from the guide and Owen's course notes, not yet run on the cluster.
# When it works, copy the commands that actually worked into env/pins.md ("HPC setup").
#
# Run on a CPU compute node (partition n2c48m24), not the login node, from the repository root:
#
#   ls /share/apps/images                      # pick a CUDA image, then:
#   SIF=/share/apps/images/<cuda-image>.sif bash scripts/setup_env.sh
#
# Optional variables: ENV_DIR (default /scratch/$USER/aec/env), OVERLAY_SRC (which empty overlay to
# copy), FAKEROOT=1 (adds --fakeroot, if the cluster needs it to write the overlay).
#
# The script is safe to re-run: it keeps an existing overlay and an existing conda, and reinstalls
# the Python packages.

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# ---------------------------------------------------------------------------------------------
# Part 2: runs inside the container, with the overlay mounted read-write at /ext3.
# ---------------------------------------------------------------------------------------------
if [[ "${1:-}" == "--inside" ]]; then
    if [[ ! -d /ext3 ]]; then
        echo "ERROR: /ext3 is missing; the overlay is not mounted." >&2
        exit 1
    fi

    if [[ ! -x /ext3/miniforge3/bin/conda ]]; then
        cd /ext3
        wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
        bash Miniforge3-Linux-x86_64.sh -b -p /ext3/miniforge3
        rm Miniforge3-Linux-x86_64.sh
    fi

    # Sourced by every job before it runs Python.
    cat > /ext3/env.sh <<'EOF'
#!/bin/bash
unset -f which
source /ext3/miniforge3/etc/profile.d/conda.sh
export PATH=/ext3/miniforge3/bin:$PATH
EOF
    # shellcheck disable=SC1091
    source /ext3/env.sh

    # Python 3.12 (LeRobot at the pinned commit needs >= 3.12); cmake for packages that build from source.
    conda install -y -q "python=3.12" pip cmake

    cd "$REPO_DIR"
    pip install -r env/requirements-hpc.txt
    pip install -e ".[dev]"

    python - <<'EOF'
import json
from importlib.metadata import distribution, version

import torch

url = json.loads(distribution("lerobot").read_text("direct_url.json") or "{}")
print("lerobot", version("lerobot"), "commit", url.get("vcs_info", {}).get("commit_id"))
print("torch", torch.__version__, "cuda build", torch.version.cuda)
EOF

    # CPU tests, including the decision-noise test, which needs torch and so cannot run in a web session.
    python -m pytest

    pip freeze > env/freeze-hpc.txt
    echo "Wrote env/freeze-hpc.txt. Commit it once the smoke test passes."
    exit 0
fi

# ---------------------------------------------------------------------------------------------
# Part 1: runs on the node. Creates the overlay, then re-runs this script inside the container.
# ---------------------------------------------------------------------------------------------
ENV_DIR="${ENV_DIR:-/scratch/$USER/aec/env}"
OVERLAY="$ENV_DIR/aec.ext3"
OVERLAY_SRC="${OVERLAY_SRC:-/share/apps/overlay-fs-ext3/overlay-15GB-500K.ext3.gz}"

RUNTIME="$(command -v apptainer || command -v singularity || true)"
if [[ -z "$RUNTIME" ]]; then
    echo "ERROR: neither apptainer nor singularity is on PATH. Are you on a compute node?" >&2
    exit 1
fi
if [[ -z "${SIF:-}" || ! -f "${SIF:-}" ]]; then
    echo "ERROR: set SIF to a CUDA container image. Candidates:" >&2
    ls /share/apps/images 2>/dev/null | grep -i cuda >&2 || echo "  (/share/apps/images not found)" >&2
    exit 1
fi

mkdir -p "$ENV_DIR"
if [[ ! -f "$OVERLAY" ]]; then
    if [[ ! -f "$OVERLAY_SRC" ]]; then
        echo "ERROR: $OVERLAY_SRC not found. Set OVERLAY_SRC to one of:" >&2
        ls /share/apps/overlay-fs-ext3 2>/dev/null >&2 || echo "  (/share/apps/overlay-fs-ext3 not found)" >&2
        exit 1
    fi
    echo "Copying an empty overlay to $OVERLAY ..."
    cp "$OVERLAY_SRC" "$OVERLAY.gz"
    gunzip "$OVERLAY.gz"
fi

FLAGS=()
if [[ "${FAKEROOT:-0}" == "1" ]]; then
    FLAGS+=(--fakeroot)
fi

echo "Installing into $OVERLAY with image $SIF ..."
"$RUNTIME" exec "${FLAGS[@]}" --overlay "$OVERLAY:rw" "$SIF" /bin/bash "$REPO_DIR/scripts/setup_env.sh" --inside

cat <<EOF

Environment built.
  overlay: $OVERLAY
  image:   $SIF
Next, from the repository root:
  sbatch --export=ALL,SIF=$SIF slurm/smoke_test.sbatch
EOF
