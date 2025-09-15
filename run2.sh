#!/bin/bash
#SBATCH --job-name=diffusion
#SBATCH --account=project_2014946
#SBATCH --partition=gpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1          # one launcher per node
#SBATCH --gres=gpu:v100:4            # Puhti GPU node has 4×V100
#SBATCH --cpus-per-task=40           # CSC rule-of-thumb: ~10 CPU/GPU on Puhti
#SBATCH --mem=320G                   # ~80 GB/GPU; total 320 GB
#SBATCH --time=72:00:00
#SBATCH --output=logs/%x_%j.out

module purge
module load pytorch                   # CSC module provides PyTorch + NCCL
# If you also use a tykky env for extra python pkgs, load it here:
# module load tykky
# source /projappl/.../venvs/your-env/bin/activate

mkdir -p logs

# Robust threading defaults (avoid libgomp warnings)
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export MKL_NUM_THREADS=$OMP_NUM_THREADS
export OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS
export NUMEXPR_NUM_THREADS=$OMP_NUM_THREADS

# Helpful NCCL/Gloo diagnostics
export NCCL_DEBUG=INFO
export NCCL_ASYNC_ERROR_HANDLING=1

# Rendezvous (CSC recommends TCP store + rdzv)  ──> docs: ml-multi
# Use current node as rdzv host and a fixed, rarely-used port
export RDZV_HOST=$(hostname)
export RDZV_PORT=29400

# If you prefer to force IPv4 on some clusters, uncomment:
# export GLOO_SOCKET_IFNAME=^lo,docker0
# export NCCL_SOCKET_IFNAME=^lo,docker0

echo "SLURM_JOB_ID=$SLURM_JOB_ID  NODES=$SLURM_JOB_NUM_NODES  RDZV=$RDZV_HOST:$RDZV_PORT"
echo "OMP_NUM_THREADS=$OMP_NUM_THREADS"

# ---- Launch: PyTorch DDP across 2 nodes × 4 procs/node = 8 GPUs total ----
# CSC pattern: one srun task per node that spawns nproc_per_node worker processes.
srun python3 -u -m torch.distributed.run \
    --nnodes=$SLURM_JOB_NUM_NODES \
    --nproc_per_node=4 \
    --rdzv_id=$SLURM_JOB_ID \
    --rdzv_backend=c10d \
    --rdzv_endpoint="$RDZV_HOST:$RDZV_PORT" \
    train.py
