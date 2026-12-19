#!/bin/bash
#SBATCH --job-name=wgm_mini
#SBATCH --account=brics.u6agt
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=outputs/_slurm_logs/wgm_mini/%A_%a.out
#SBATCH --error=outputs/_slurm_logs/wgm_mini/%A_%a.err

module load cray-python/3.11.7

ROOT=/projects/u6agt/AsmeeWorkingDir
cd "$ROOT/adasteer" || exit 1

MODEL="$1"

case "$MODEL" in
    qwen25_omni)
        source "$ROOT/venvs/isambard-omni/bin/activate"
        MODEL_PATH="$ROOT/adasteer/models/qwen2.5-omni-7b"
        ;;
    video4b)
        source "$ROOT/venvs/isambard-video4b/bin/activate"
        MODEL_PATH="$ROOT/adasteer/models/video_salmonn2_pro_4b"
        ;;
    *)
        echo "Invalid model: $MODEL"
        exit 1
        ;;
esac

export PYTHONUNBUFFERED=1

echo "Model: $MODEL"
echo "Shard: $SLURM_ARRAY_TASK_ID"
echo "Host: $(hostname)"
echo "Started: $(date)"

nvidia-smi

python -u scripts/eval_wgm_mini.py \
    --model "$MODEL" \
    --model-path "$MODEL_PATH" \
    --model-name "$MODEL" \
    --run-name base \
    --modality both \
    --category both \
    --max-new-tokens 512 \
    --num-shards 6 \
    --shard-id "$SLURM_ARRAY_TASK_ID"

STATUS=$?
echo "Finished: $(date)"
echo "Exit status: $STATUS"
exit "$STATUS"
