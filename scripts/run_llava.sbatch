#!/bin/bash
#SBATCH --job-name=mmfm_full_llava
#SBATCH --output=logs/full_llava_%j.out
#SBATCH --error=logs/full_llava_%j.err
#SBATCH --time=06:00:00
#SBATCH --gres=gpu:a40:1
#SBATCH --partition=a40
#SBATCH --cpus-per-task=16

# UPDATE: point to your conda installation
source "${HOME}/miniconda3/etc/profile.d/conda.sh"
conda activate uni

source /etc/profile.d/modules.sh 2>/dev/null || source /usr/share/Modules/init/bash 2>/dev/null || true
module load cuda/11.8.0 2>/dev/null || export CUDA_HOME=/apps/SPACK/0.19.1/opt/linux-almalinux8-zen/gcc-8.5.0/cuda-11.8.0-qrwohrlyazyilia56tybqfm5k3k6kiom

export HF_HOME="${HOME}/.cache/huggingface"
export TRANSFORMERS_CACHE="${HOME}/.cache/huggingface"
export HF_DATASETS_CACHE="${HOME}/.cache/huggingface/datasets"

# UPDATE: set to your project root
PROJECT_DIR="${HOME}/MMFM_Project"
DATA_DIR="${PROJECT_DIR}/data/spooky_bench"
TDP_OUTPUT="${PROJECT_DIR}/tdp_output_v10"
EVAL_OUTPUT="${PROJECT_DIR}/outputs/llava"
TDS_OUTPUT="${PROJECT_DIR}/tds_output"

MODEL="llava"
DEVICE="cuda"
CATEGORIES="words shapes objects videos"

cd "${PROJECT_DIR}"

echo "========================================================"
echo "  MMFM: full pipeline (LLaVA-NeXT v1.6 7B)"
echo "  job=${SLURM_JOB_ID}  node=$(hostname)  start=$(date)"
echo "========================================================"

python -c "import torch; print(f'PyTorch {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"

# step 1: main evaluation (B1, B2-mean, B2-median, P1-TDP) -- no B3, LLaVA is image-only
python -m spookybench.evaluate \
    --data_dir "${DATA_DIR}" \
    --metadata_csv "${DATA_DIR}/SpookyBenchDatasets/spookybench_metadata.csv" \
    --output_dir "${EVAL_OUTPUT}" \
    --categories ${CATEGORIES} \
    --model "${MODEL}" \
    --device ${DEVICE} \
    --baselines B1 B2-mean B2-median P1-TDP \
    --flow_method farneback \
    --decode_style binary \
    --tdp_output "${TDP_OUTPUT}"

# step 2: TDS audit (P1-TDP only)
for corruption in reverse shuffle fps_4x freeze; do
    TDS_CORR="${TDS_OUTPUT}/${corruption}"
    TDS_SBD="${TDS_CORR}/SpookyBenchDatasets"
    mkdir -p "${TDS_SBD}"
    for catdir in words shapes images videos; do
        if [ -d "${TDS_CORR}/${catdir}" ] && [ ! -e "${TDS_SBD}/${catdir}" ]; then
            ln -sf "${TDS_CORR}/${catdir}" "${TDS_SBD}/${catdir}"
        fi
    done
    if [ ! -e "${TDS_SBD}/spookybench_metadata.csv" ]; then
        ln -sf "${DATA_DIR}/SpookyBenchDatasets/spookybench_metadata.csv" "${TDS_SBD}/spookybench_metadata.csv"
    fi
done

if [ ! -d "${TDS_OUTPUT}/reverse" ] || [ -z "$(ls -A ${TDS_OUTPUT}/reverse/ 2>/dev/null)" ]; then
    echo "  creating corrupted datasets..."
    python -m spookybench.tds \
        --data_dir "${DATA_DIR}" \
        --output_dir "${TDS_OUTPUT}" \
        --corruptions reverse shuffle fps_4x freeze \
        --categories words shapes images videos \
        --create_only
fi

for corruption in reverse shuffle fps_4x freeze; do
    echo "  evaluating corrupted: ${corruption}..."
    python -m spookybench.evaluate \
        --data_dir "${TDS_OUTPUT}/${corruption}" \
        --metadata_csv "${DATA_DIR}/SpookyBenchDatasets/spookybench_metadata.csv" \
        --output_dir "${EVAL_OUTPUT}/tds_${corruption}" \
        --categories ${CATEGORIES} \
        --model "${MODEL}" \
        --device ${DEVICE} \
        --baselines P1-TDP \
        --flow_method farneback \
        --decode_style binary \
        --tdp_output "${TDP_OUTPUT}"
done

echo "========================================================"
echo "  done: $(date)"
echo "========================================================"
