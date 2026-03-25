# MMFM Project: Diagnosing and Mitigating Time-Blindness in VLMs

This repository contains code for the Temporal Decoding Preprocessor (TDP) and evaluation pipeline for SpookyBench and TVBench.

## Setup

```bash
# Clone the repo
git clone https://github.com/saeedadeeb103/MMFM_Project.git
cd MMFM_Project

# Create conda environment and install dependencies
conda create -n mmfm python=3.10 -y
conda activate mmfm
pip install -r requirements.txt
```

## Download Data

### SpookyBench

```bash
bash download_spookybench.sh
```

This downloads the SpookyBench dataset from HuggingFace and clones the original evaluation repo. The dataset goes to `data/spooky_bench/`.

### TVBench (optional)

TVBench videos need to be downloaded separately. Use the built-in preparation script:

```bash
python -m spookybench.tvbench_eval --prepare_videos --tvbench_root data/tvbench_videos
```

Add `--no_egocentric` to skip egocentric clips (faster download). Videos are placed under `data/tvbench_videos/`.

## Running Experiments

### With Hydra (single run)

```bash
# Qwen2.5-VL-7B (default)
python run.py

# Qwen2.5-VL-3B
python run.py model=qwen_3b

# LLaVA-NeXT
python run.py model=llava
```

### With SLURM (full pipeline)

Each script runs the full evaluation (all baselines + TDS audit) for one model. Before submitting, edit the `# UPDATE` lines at the top of each script to match your system paths.

```bash
mkdir -p logs

# Qwen2.5-VL-3B
sbatch scripts/run_qwen_3b.sbatch

# Qwen2.5-VL-7B (includes ablation studies)
sbatch scripts/run_qwen_7b.sbatch

# LLaVA-NeXT-Mistral-7B (image-only, no B3 baseline)
sbatch scripts/run_llava.sbatch
```

### TVBench evaluation

```bash
# Default: action_count, 100 samples, binary decode
sbatch scripts/run_tvbench.sbatch

# Override task and sample count
sbatch --export=ALL,TASK=moving_direction,N=100 scripts/run_tvbench.sbatch

# Grayscale decode variant
sbatch --export=ALL,TASK=action_count,N=100,DECODE_STYLE=grayscale scripts/run_tvbench.sbatch
```

## Project Structure

```
MMFM_Project/
├── spookybench/           # Main package
│   ├── evaluate.py        # VLM backends and baseline evaluation
│   ├── tdp_pipeline.py    # Temporal Decoding Preprocessor
│   ├── tds.py             # Temporal Dependency Score
│   ├── tvbench_eval.py    # TVBench evaluation
│   ├── ablation.py        # Ablation studies
│   ├── figures.py         # Figure generation
│   └── visualize.py       # Visualization utilities
├── conf/                  # Hydra config files
│   ├── config.yaml
│   ├── model/             # Per-model configs
│   └── tdp/               # TDP hyperparameter configs
├── scripts/               # SLURM job scripts
├── run.py                 # Hydra entry point
├── download_spookybench.sh
└── requirements.txt
```

## Models

| Model | Type | HuggingFace ID |
|-------|------|----------------|
| Qwen2.5-VL-3B | Video+Image | `Qwen/Qwen2.5-VL-3B-Instruct` |
| Qwen2.5-VL-7B | Video+Image | `Qwen/Qwen2.5-VL-7B-Instruct` |
| LLaVA-NeXT-7B | Image-only | `llava-hf/llava-v1.6-mistral-7b-hf` |

Models are downloaded automatically on first run via HuggingFace. Set `HF_HOME` to control where they are cached.

## Hardware

Experiments were run on a single NVIDIA A40 (48 GB). Each full pipeline (baselines + TDS) takes 2-6 hours depending on the model.
