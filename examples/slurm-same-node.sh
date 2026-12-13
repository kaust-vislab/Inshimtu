#!/bin/bash
# Gray-Scott and Inshimtu 2 on one node, through node-local /tmp: the
# simulation's files never touch the shared file system. Only the images
# (written by the Catalyst script to its output directory) do.
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --time=00:30:00

# ParaView with Catalyst 2's Python bindings on PYTHONPATH (see README)
module load paraview        # site-specific

STAGE=/tmp/$SLURM_JOB_ID/out
INSHIMTU=/path/to/Inshimtu
export PYTHONPATH=$INSHIMTU:$PYTHONPATH

# 6 simulation ranks write into the stage; 2 Inshimtu ranks read it.
# The simulation must write into the stage: here settings.json's "output" is
# set to it first. ({stage} in the simulation's command line is also replaced,
# and the simulation sees the directory as $INSHIMTU_STAGE.)
mkdir -p "$STAGE"
sed "s#\"output\": *\"[^\"]*\"#\"output\": \"$STAGE/gs\"#" settings.json > settings-stage.json
python3 -m inshimtu2.launch --ranks 2 --mpiexec "srun --overlap -n" --stage "$STAGE" \
    -- srun --overlap -n 6 ./gray-scott settings-stage.json \
    -- --pattern 'grayScott_step-(\d+)\.pvti' --recursive --script catalyst-extract-jpg.py \
       --catalyst-lib "$PARAVIEW_INSTALL/lib/catalyst" --perf-dir "$SLURM_SUBMIT_DIR"
