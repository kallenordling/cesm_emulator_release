#!/bin/bash
#SBATCH --job-name=pred_trefht
#SBATCH --account=project_2014946
#SBATCH --partition=gpu                 # Puhti: 'gpu'
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4             # 1 task per GPU
#SBATCH --cpus-per-task=10              # ~10 CPU / GPU (Puhti-ohje)
#SBATCH --mem=320G                      # ~95–100G per GPU (yhteensä)
#SBATCH --time=10:00:00
#SBATCH --gres=gpu:v100:4               # Pyydä 4 kpl V100-GPU:ta (typed GRES)
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -eo pipefail

module purge
module load pytorch tykky

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
mkdir -p logs predicted

# Ei mitään GPU-asetuksia srun:lle → vältytään GRES-sekoituksilta
srun --hint=nomultithread --gpu-bind=closest \
     bash -lc 'python make_predict.py --worker-id "$SLURM_PROCID" --num-workers "$SLURM_NTASKS"'
