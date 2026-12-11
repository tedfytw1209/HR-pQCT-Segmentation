#!/bin/bash
# Segment HR-pQCT AIMs with the U-Net and compare with the reference masks (segment_and_compare.py). GPU version.
# Written for IU Big Red 200; for the CPU-only version see segment_and_compare_cpu.slurm.
#
# Submit FROM THE REPOSITORY FOLDER (the model is read from ./trained_models):
#
#   cd /path/to/HR-pQCT-Segmentation
#   sbatch slurm/segment_and_compare.slurm
#
# Change inputs without editing this file (defaults are below):
#
#   sbatch --export=ALL,DATA_ROOT=/path/to/scans,OUTPUT_DIR=results/run2 slurm/segment_and_compare.slurm
#   sbatch --export=ALL,EXTRA_ARGS="--compare-only" slurm/segment_and_compare.slurm
#
# Quick test, first scan only:
#
#   sbatch -t 0:30:00 --export=ALL,EXTRA_ARGS="--limit 1" slurm/segment_and_compare.slurm
#
#SBATCH --job-name=hrpqct-seg-compare
#SBATCH --account=r01682
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail

# ---- inputs (override with --export) --------------------------------------------------------------------------------
ENV_NAME="${ENV_NAME:-bl_torch}"
DATA_ROOT="${DATA_ROOT:-/N/project/QCT01/samples}"
MODEL_LABEL="${MODEL_LABEL:-radius_tibia_final}"
OUTPUT_DIR="${OUTPUT_DIR:-results/samples}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
USE_CUDA="${USE_CUDA:-1}"   # the CPU script sets this to 0

# ---- environment ----------------------------------------------------------------------------------------------------
cd "${SLURM_SUBMIT_DIR:-.}"

if command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
    conda activate "$ENV_NAME"
elif [ -x "$HOME/.conda/envs/$ENV_NAME/bin/python" ]; then
    export PATH="$HOME/.conda/envs/$ENV_NAME/bin:$PATH"
else
    echo "ERROR: cannot find conda or the '$ENV_NAME' environment. Load conda (or its module) before sbatch." >&2
    exit 1
fi

for f in segment_and_compare.py "trained_models/$MODEL_LABEL.pth" "trained_models/$MODEL_LABEL.yaml"; do
    if [ ! -f "$f" ]; then
        echo "ERROR: $f not found in $(pwd). Submit from the repository folder." >&2
        exit 1
    fi
done

echo "Job $SLURM_JOB_ID on $(hostname), started $(date)"
echo "data:   $DATA_ROOT"
echo "model:  $MODEL_LABEL"
echo "output: $OUTPUT_DIR"
echo "extra:  $EXTRA_ARGS"
python -c "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())"

CUDA_FLAG=""
if [ "$USE_CUDA" = "1" ]; then
    CUDA_FLAG="--cuda"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
else
    # let PyTorch use every CPU the job was given
    export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
    echo "CPU only, $OMP_NUM_THREADS threads"
fi

# ---- run ------------------------------------------------------------------------------------------------------------
# shellcheck disable=SC2086  # CUDA_FLAG and EXTRA_ARGS are meant to split into separate arguments
python -u segment_and_compare.py "$DATA_ROOT" "$MODEL_LABEL" --output-dir "$OUTPUT_DIR" $CUDA_FLAG $EXTRA_ARGS

echo "Finished $(date)"
