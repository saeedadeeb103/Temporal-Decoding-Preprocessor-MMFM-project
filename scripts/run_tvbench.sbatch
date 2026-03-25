#!/bin/bash
#SBATCH --job-name=tvbench
#SBATCH --output=logs/tvbench_%j.out
#SBATCH --error=logs/tvbench_%j.err
#SBATCH --time=06:00:00
#SBATCH --gres=gpu:a40:1
#SBATCH --partition=a40
#SBATCH --cpus-per-task=16

# UPDATE: point to your conda installation
source "${HOME}/miniconda3/etc/profile.d/conda.sh"
conda activate uni

export HF_HOME="${HOME}/.cache/huggingface"
export TRANSFORMERS_CACHE="${HOME}/.cache/huggingface"

# UPDATE: set to your project root
PROJECT="${HOME}/MMFM_Project"
TVROOT="${PROJECT}/data/tvbench_videos"

cd "${PROJECT}"

# One-time setup (large download). Uncomment only when ${TVROOT} is empty:
# python -m spookybench.tvbench_eval --prepare_videos --tvbench_root "${TVROOT}"
# Add --no_egocentric for a faster setup without egocentric_sequence.

# Defaults here; override at submit time, e.g.:
#   sbatch --export=ALL,TASK=moving_direction,N=100 scripts/run_tvbench.sbatch
# TDP ablations (same N and task rows as binary runs; output name includes decode style):
#   sbatch --export=ALL,TASK=action_count,N=100,DECODE_STYLE=grayscale scripts/run_tvbench.sbatch
#   sbatch --export=ALL,TASK=moving_direction,N=100,DECODE_STYLE=grayscale scripts/run_tvbench.sbatch
# Optional: TDP_CATEGORY=videos (softer morphology) or FLOW_METHOD=raft
# Same first N rows for B3 (no TDP) and P1 (TDP).
# Suggested tasks (videos present if you ran full --prepare_videos):
#   moving_direction      — motion-heavy; strongest link to what TDP encodes
#   object_shuffle        — temporal order of objects
#   action_sequence       — long-range ordering
#   action_localization   — temporal localization
#   scene_transition      — scene boundary in time
#   object_count          — counting (often appearance-heavy)
#   unexpected_action     — only 82 clips (N=100 runs all)
#   egocentric_sequence   — needs 4.*–5.* zips unpacked
TASK="${TASK:-action_count}"
N="${N:-100}"
# binary: motion silhouette only (hard for appearance/counting). grayscale: masked temporal appearance.
DECODE_STYLE="${DECODE_STYLE:-binary}"
TDP_CATEGORY="${TDP_CATEGORY:-objects}"
FLOW_METHOD="${FLOW_METHOD:-farneback}"
# Default binary keeps legacy basename; other decode styles get a distinct file for side-by-side comparison.
if [[ -n "${OUTPUT_JSON:-}" ]]; then
  OUT_JSON="${OUTPUT_JSON}"
elif [[ "${DECODE_STYLE}" == "binary" ]]; then
  OUT_JSON="${PROJECT}/outputs/tvbench/${TASK}_qwen7b_n${N}.json"
else
  OUT_JSON="${PROJECT}/outputs/tvbench/${TASK}_qwen7b_n${N}_dec-${DECODE_STYLE}.json"
fi

python -m spookybench.tvbench_eval \
  --tvbench_root "${TVROOT}" \
  --tasks "${TASK}" \
  --methods B3 P1 \
  --max_samples "${N}" \
  --model qwen-7b \
  --device cuda \
  --tdp_device cuda \
  --tdp_category "${TDP_CATEGORY}" \
  --flow_method "${FLOW_METHOD}" \
  --decode_style "${DECODE_STYLE}" \
  --output_json "${OUT_JSON}"
