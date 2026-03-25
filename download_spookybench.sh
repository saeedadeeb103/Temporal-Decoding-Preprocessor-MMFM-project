#!/bin/bash
# Download SpookyBench dataset and clone the evaluation code
# Usage: bash download_spookybench.sh

set -e

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
DATA_DIR="${PROJECT_DIR}/data"
EVAL_DIR="${PROJECT_DIR}/time-blindness"

echo "============================================"
echo " SpookyBench Setup Script"
echo "============================================"

# --- 1. Download the SpookyBench dataset from HuggingFace ---
echo ""
echo "[1/4] Downloading SpookyBench dataset from HuggingFace..."
mkdir -p "${DATA_DIR}"

if [ -d "${DATA_DIR}/spooky_bench" ]; then
    echo "  -> Dataset already exists at ${DATA_DIR}/spooky_bench, skipping download."
else
    cd "${DATA_DIR}"
    wget -q --show-progress https://huggingface.co/datasets/timeblindness/spooky-bench/resolve/main/spooky_bench.zip
    echo "[2/4] Unzipping dataset..."
    unzip -q spooky_bench.zip
    rm spooky_bench.zip
    echo "  -> Dataset extracted to ${DATA_DIR}/spooky_bench"
fi

# --- 2. Clone the SpookyBench evaluation code ---
echo ""
echo "[3/4] Cloning SpookyBench evaluation repository..."
if [ -d "${EVAL_DIR}" ]; then
    echo "  -> Repository already cloned at ${EVAL_DIR}, pulling latest..."
    cd "${EVAL_DIR}"
    git pull
else
    cd "${PROJECT_DIR}"
    git clone https://github.com/TimeBlindness/time-blindness.git
    echo "  -> Repository cloned to ${EVAL_DIR}"
fi

# --- 3. Summary ---
echo ""
echo "[4/4] Setup complete!"
echo "============================================"
echo " Dataset location: ${DATA_DIR}/spooky_bench"
echo " Eval code location: ${EVAL_DIR}"
echo ""
echo " Dataset structure:"
echo "   spooky_bench/"
echo "   ├── SpookyBenchDatasets/"
echo "   │   ├── words/     (210 videos)"
echo "   │   ├── shapes/    (28 videos)"
echo "   │   ├── objects/   (156 videos)"
echo "   │   └── videos/    (57 videos)"
echo "   └── metadata.csv"
echo "============================================"
echo ""
echo "Next steps:"
echo "  1. Install Python dependencies: pip install -r requirements.txt"
echo "  2. Run TDP pipeline: python tdp_pipeline.py --data_dir ${DATA_DIR}/spooky_bench"
echo "  3. Run evaluation: python evaluate_spookybench.py --data_dir ${DATA_DIR}/spooky_bench"
