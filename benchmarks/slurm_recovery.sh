#!/bin/bash
# Run recovery.py on one cluster node. Usage:
#   sbatch benchmarks/slurm_recovery.sh OUT.jsonl "COND ..." "SEED ..." "METHOD ..." [EPOCHS]
#SBATCH --job-name=whobpyt-recovery
#SBATCH --partition=medium
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=11:00:00
#SBATCH --output=benchmarks/results/slurm-%j.log
PY=/external/rprshnas01/netdata_kcni/jglab/MemberSpaces/jdg/Software/miniforge3/envs/whobpyt_py312/bin/python
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
$PY benchmarks/recovery.py --out "$1" --conditions $2 --seeds $3 --methods $4 \
    --epochs "${5:-25}" --jobs "$SLURM_CPUS_PER_TASK"
