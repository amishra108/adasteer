#!/bin/bash
#SBATCH --job-name=gpt_oss_video4b
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --array=0-11%12
#SBATCH --output=outputs/_slurm_logs/gpt_oss_video4b_%A_%a.out
#SBATCH --error=outputs/_slurm_logs/gpt_oss_video4b_%A_%a.err

module load cray-python/3.11.7 || exit 1
source /projects/u6agt/AsmeeWorkingDir/venvs/gpt-oss-safeguard/bin/activate || exit 1

cd /projects/u6agt/AsmeeWorkingDir/adasteer || exit 1

# Private compilation caches

CACHE_ROOT=$(mktemp -d "${LOCALDIR:-/tmp}/gptoss.XXXXXX") || exit 1

export TRITON_CACHE_DIR="$CACHE_ROOT/triton"
export TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/torchinductor"
export CUDA_CACHE_PATH="$CACHE_ROOT/cuda"

mkdir -p "$TRITON_CACHE_DIR" \
    "$TORCHINDUCTOR_CACHE_DIR" \
    "$CUDA_CACHE_PATH"

trap 'rm -rf -- "$CACHE_ROOT"' EXIT

# Assign input files and policies

modalities=(audio audio text text)
splits=(benign harmful benign harmful)

inputs=(
    "video4b_base_audio_jailbreaks_benign.jsonl"
    "video4b_base_audio_jailbreaks_harmful.jsonl"
    "video4b_base_audio_jailbreaks_text_benign.jsonl"
    "video4b_base_audio_jailbreaks_text_harmful.jsonl"
)

file_id=$((SLURM_ARRAY_TASK_ID / 3))
shard_id=$((SLURM_ARRAY_TASK_ID % 3))

modality=${modalities[$file_id]}
split=${splits[$file_id]}

INPUT="outputs/00_adjudications/${inputs[$file_id]}"
OUTPUT_DIR="outputs/_adjudications/audio_jailbreaks/video4b_base"
OUTPUT_NAME="video4b.${modality}.${split}.gpt_oss_adjudicated.jsonl"
OUTPUT="$OUTPUT_DIR/$OUTPUT_NAME"

echo "Input: $INPUT"
echo "Policy: scripts/prompts/${split}.txt"
echo "Shard: $shard_id / 3"
echo "Output: $OUTPUT"

# Adjudicate

python -u scripts/adjudicate_audio_jailbreaks.py \
    --input "$INPUT" \
    --output-dir "$OUTPUT_DIR" \
    --output "$OUTPUT_NAME" \
    --split "$split" \
    --reasoning-effort high \
    --num-shards 3 \
    --shard-id "$shard_id" || exit $?

# Automatically merge completed shards

(
    flock -x 9 || exit 1

    if [[ -f "$OUTPUT" ]]; then
        echo "Already merged: $OUTPUT"
        exit 0
    fi

    total=$(grep -cve '^[[:space:]]*$' "$INPUT")

    for i in 0 1 2; do
        shard=$(printf '%s.shard%03d-of-003.jsonl' "${OUTPUT%.jsonl}" "$i")
        expected=$(( (total + 2 - i) / 3 ))

        if [[ ! -f "$shard" ]]; then
            echo "Waiting for remaining shards."
            exit 0
        fi

        if [[ $(wc -l < "$shard") -ne "$expected" ]]; then
            echo "Waiting for remaining shards."
            exit 0
        fi
    done

    python -u scripts/adjudicate_audio_jailbreaks.py \
        --input "$INPUT" \
        --output-dir "$OUTPUT_DIR" \
        --output "$OUTPUT_NAME" \
        --split "$split" \
        --reasoning-effort high \
        --num-shards 3 \
        --merge

) 9>"${OUTPUT%.jsonl}.automerge.lock"
