#!/bin/bash
# CPU-only version of segment_and_compare.slurm (IU Big Red 200, partition "general").
# Slower than the GPU job, but useful when the GPU queue is busy. It runs the same steps:
# this file only sets the CPU resources and then calls segment_and_compare.slurm with USE_CUDA=0.
#
# Submit FROM THE REPOSITORY FOLDER:
#
#   cd /path/to/HR-pQCT-Segmentation
#   sbatch slurm/segment_and_compare_cpu.slurm
#   sbatch --export=ALL,EXTRA_ARGS="--limit 1" slurm/segment_and_compare_cpu.slurm      # first scan only
#
# The same --export variables work as for the GPU script (DATA_ROOT, OUTPUT_DIR, MODEL_LABEL, EXTRA_ARGS).
#
#SBATCH --job-name=hrpqct-seg-compare-cpu
#SBATCH --account=r01682
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail
export USE_CUDA=0
exec bash "${SLURM_SUBMIT_DIR:-.}/slurm/segment_and_compare.slurm"
