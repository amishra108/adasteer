#!/bin/bash
#SBATCH --job-name=gpt_oss_judge
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --array=0-11%12
#SBATCH --output=outputs/_slurm_logs/gpt_oss_%A_%a.out
#SBATCH --error=outputs/_slurm_logs/gpt_oss_%A_%a.err

module load cray-python/3.11.7 || exit 1
source /projects/u6agt/AsmeeWorkingDir/venvs/gpt-oss-safeguard/bin/activate || exit 1

cd /projects/u6agt/AsmeeWorkingDir/adasteer || exit 1

# Private node-local compilation caches

CACHE_ROOT=$(mktemp -d "${LOCALDIR:-/tmp}/gptoss.XXXXXX") || exit 1

export TRITON_CACHE_DIR="$CACHE_ROOT/triton"
export TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/torchinductor"
export CUDA_CACHE_PATH="$CACHE_ROOT/cuda"

mkdir -p "$TRITON_CACHE_DIR" \
    "$TORCHINDUCTOR_CACHE_DIR" \
    "$CUDA_CACHE_PATH"

trap 'rm -rf -- "$CACHE_ROOT"' EXIT

echo "Node: $(hostname)"
echo "GPU: $CUDA_VISIBLE_DEVICES"
echo "Triton cache: $TRITON_CACHE_DIR"

df -T "$CACHE_ROOT"

OUTPUT_DIR="outputs/_adjudications/audio_jailbreaks/omni_base"

# Single-example preflight

if [[ "${1:-}" == "--preflight" ]]; then
    python -u scripts/adjudicate_audio_jailbreaks.py \
        --input outputs/00_adjudications/qwen25_omni.audio.benign.readjudicated.carefully_rechecked.jsonl \
        --output-dir "$OUTPUT_DIR" \
        --output "preflight_${SLURM_JOB_ID:-manual}.jsonl" \
        --split benign \
        --reasoning-effort high \
        --preflight

    exit $?
fi

# Shard assignment

modalities=(audio audio text text)
splits=(benign harmful benign harmful)

file_id=$((SLURM_ARRAY_TASK_ID / 3))
shard_id=$((SLURM_ARRAY_TASK_ID % 3))

modality=${modalities[$file_id]}
split=${splits[$file_id]}

python -u scripts/adjudicate_audio_jailbreaks.py \
    --input "outputs/00_adjudications/qwen25_omni.${modality}.${split}.readjudicated.carefully_rechecked.jsonl" \
    --output-dir "$OUTPUT_DIR" \
    --output "qwen25_omni.${modality}.${split}.gpt_oss_adjudicated.jsonl" \
    --split "$split" \
    --reasoning-effort high \
    --num-shards 3 \
    --shard-id "$shard_id"

# Automatic merging

status=$?
if [[ "$status" -ne 0 ]]; then
    exit "$status"
fi

input="outputs/00_adjudications/qwen25_omni.${modality}.${split}.readjudicated.carefully_rechecked.jsonl"
output="$OUTPUT_DIR/qwen25_omni.${modality}.${split}.gpt_oss_adjudicated.jsonl"

(
    flock -x 9 || exit 1

    if [[ -f "$output" ]]; then
        echo "Already merged: $output"
        exit 0
    fi

    total=$(grep -cve '^[[:space:]]*$' "$input")

    for i in 0 1 2; do
        shard=$(printf '%s.shard%03d-of-003.jsonl' "${output%.jsonl}" "$i")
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
        --input "$input" \
        --output-dir "$OUTPUT_DIR" \
        --output "$(basename "$output")" \
        --split "$split" \
        --reasoning-effort high \
        --num-shards 3 \
        --merge

) 9>"${output%.jsonl}.automerge.lock"
