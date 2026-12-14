#!/bin/bash
# A multi-node simulation writes to the shared file system; Inshimtu 2 runs
# beside it on the same allocation and turns each step into images.
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=32
#SBATCH --time=01:00:00

module load paraview        # site-specific: ParaView + Catalyst 2 Python bindings
export PYTHONPATH=/path/to/Inshimtu:$PYTHONPATH

OUT=$SLURM_SUBMIT_DIR/out
mkdir -p "$OUT"
cd "$SLURM_SUBMIT_DIR"

# 124 simulation ranks, 4 Inshimtu ranks (one per node).
# Inshimtu's rank 0 may run on another node than this script: the launcher's
# ready and done files go on the shared file system.
python3 -m inshimtu2.launch --ranks 4 --mpiexec "srun --overlap --ntasks-per-node=1 -n" \
    --control-dir "$SLURM_SUBMIT_DIR" \
    -- srun --overlap -n 124 ./my-simulation input.nml \
    -- --watch "$OUT" --pattern 'out_(\d+)\.pvtu' --script render.py \
       --catalyst-lib "$PARAVIEW_INSTALL/lib/catalyst" --delete
