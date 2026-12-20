#!/bin/bash
#SBATCH --job-name=wgm_judge
#SBATCH --account=brics.u6agt
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=outputs/_slurm_logs/wgm_adjudication/%A_%a.out
#SBATCH --error=outputs/_slurm_logs/wgm_adjudication/%A_%a.err

module load cray-python/3.11.7

ROOT=/projects/u6agt/AsmeeWorkingDir
source "$ROOT/venvs/gpt-oss-safeguard/bin/activate" || exit 1
cd "$ROOT/adasteer" || exit 1

export PYTHONUNBUFFERED=1

MODEL="$1"
MODALITY="$2"

INPUT="outputs/_evaluations/wgm_mini/$MODEL/base/responses.all.$MODALITY.jsonl"

echo "Model: $MODEL"
echo "Modality: $MODALITY"
echo "Input: $INPUT"
echo "Shard: $SLURM_ARRAY_TASK_ID"
echo "Started: $(date)"

if [ ! -f "$INPUT" ]; then
    echo "Missing merged evaluation: $INPUT"
    exit 1
fi

nvidia-smi

python -u scripts/adjudicate_wgm_mini.py \
    --input "$INPUT" \
    --model-path "$ROOT/models/gpt-oss-safeguard-20b" \
    --category both \
    --reasoning-effort high \
    --max-new-tokens 4096 \
    --num-shards 3 \
    --shard-id "$SLURM_ARRAY_TASK_ID" \
    "${@:3}"

STATUS=$?
echo "Finished: $(date)"
echo "Exit status: $STATUS"
exit "$STATUS"
