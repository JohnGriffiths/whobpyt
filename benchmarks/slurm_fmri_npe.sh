#!/bin/bash
# Run the fMRI NPE benchmark end to end on one node:
#   sbatch benchmarks/slurm_fmri_npe.sh
#SBATCH --job-name=whobpyt-fmri-npe
#SBATCH --partition=medium
#SBATCH --cpus-per-task=24
#SBATCH --mem=64G
#SBATCH --time=6:00:00
#SBATCH --output=benchmarks/results/slurm-fmri-npe-%j.log
PY=/external/rprshnas01/netdata_kcni/jglab/MemberSpaces/jdg/Software/miniforge3/envs/whobpyt_py312/bin/python
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
set -e
$PY benchmarks/fmri_npe.py bank --tasks 0-41 --jobs 24
$PY benchmarks/fmri_npe.py train --features all ac fc --jobs 24
$PY benchmarks/fmri_npe.py evaluate --features all ac fc --jobs 24
