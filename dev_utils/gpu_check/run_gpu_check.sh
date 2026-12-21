#!/bin/bash
# Runs the GPU check of run_task.sh (src/utils/gpu_check.py) on the job's GPUs; see run_gpu_check.sub.
# Sources set_env_vars.sh as run_task.sh does: its PATH (module load cuda) is where apptainer --nv finds nvidia-smi.
# Usage: bash dev_utils/gpu_check/run_gpu_check.sh <number of GPUs> <gpu_checks.jsonl>
source src/commit_utils/set_env_vars.sh
python3 src/utils/gpu_check.py "${POST_TRAIN_BENCH_CONTAINERS_DIR}/${POST_TRAIN_BENCH_CONTAINER_NAME}.sif" "$1" "$2"
