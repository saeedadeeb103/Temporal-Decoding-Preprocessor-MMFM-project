"""
Temporal Dependency Score (TDS).

TDS = 1 - (acc_corrupted / acc_original)

  TDS ~= 1.0  ->  method genuinely relies on temporal order
  TDS ~= 0.0  ->  method exploits non-temporal shortcuts

Supported corruptions: reverse, shuffle, fps reduction, subsample, freeze.
"""

import os
import json
import argparse
import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm

from spookybench.tdp_pipeline import load_video_frames


def corrupt_reverse(frames: np.ndarray) -> np.ndarray:
    return frames[::-1].copy()


def corrupt_shuffle(frames: np.ndarray, seed: int = 42) -> np.ndarray:
    rng = np.random.RandomState(seed)
    indices = rng.permutation(len(frames))
    return frames[indices].copy()


def corrupt_fps_reduction(frames: np.ndarray, factor: int = 4) -> np.ndarray:
    return frames[::factor].copy()


def corrupt_temporal_subsample(frames: np.ndarray, k: int = 4) -> np.ndarray:
    indices = np.linspace(0, len(frames) - 1, k, dtype=int)
    return frames[indices].copy()


def corrupt_freeze(frames: np.ndarray) -> np.ndarray:
    frozen = np.repeat(frames[0:1], len(frames), axis=0)
    return frozen


CORRUPTION_FUNCTIONS = {
    "reverse": corrupt_reverse,
    "shuffle": corrupt_shuffle,
    "fps_2x": lambda f: corrupt_fps_reduction(f, factor=2),
    "fps_4x": lambda f: corrupt_fps_reduction(f, factor=4),
    "subsample_4": lambda f: corrupt_temporal_subsample(f, k=4),
    "subsample_8": lambda f: corrupt_temporal_subsample(f, k=8),
    "freeze": corrupt_freeze,
}


def compute_tds(accuracy_original: float, accuracy_corrupted: float) -> float:
    """TDS = 1 - (acc_corrupted / acc_original), clamped to [0, 1]."""
    if accuracy_original <= 0:
        return 0.0
    
    tds = 1.0 - (accuracy_corrupted / accuracy_original)
    return max(0.0, min(1.0, tds))


def create_corrupted_video(video_path: str, corruption_type: str,
                            output_dir: str, max_frames: int = 32) -> str:
    """Apply temporal corruption to a video and save the result."""
    os.makedirs(output_dir, exist_ok=True)
    
    frames = load_video_frames(video_path, max_frames=max_frames)
    
    corrupt_fn = CORRUPTION_FUNCTIONS.get(corruption_type)
    if corrupt_fn is None:
        raise ValueError(f"Unknown corruption: {corruption_type}")
    
    corrupted_frames = corrupt_fn(frames)
    
    stem = Path(video_path).stem
    output_path = os.path.join(output_dir, f"{stem}_{corruption_type}.mp4")
    
    H, W = corrupted_frames.shape[1], corrupted_frames.shape[2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_path, fourcc, 10, (W, H))
    
    for frame in corrupted_frames:
        writer.write(frame)
    writer.release()
    
    return output_path


def run_tds_audit(original_results: dict, corrupted_results: dict,
                   corruption_type: str) -> dict:
    """Compute per-category TDS given original and corrupted accuracy dicts."""
    report = {"corruption_type": corruption_type}
    
    for category in original_results:
        if category in corrupted_results:
            acc_orig = original_results[category]["accuracy"]
            acc_corr = corrupted_results[category]["accuracy"]
            tds = compute_tds(acc_orig, acc_corr)
            
            report[category] = {
                "accuracy_original": acc_orig,
                "accuracy_corrupted": acc_corr,
                "tds": tds
            }
    
    return report


def create_corrupted_dataset(data_dir: str, output_base: str,
                              corruption_types: list = None,
                              categories: list = None,
                              max_frames: int = 32,
                              max_videos: int = None):
    """Create temporally corrupted copies of SpookyBench videos."""
    if corruption_types is None:
        corruption_types = ["reverse", "shuffle", "fps_4x", "freeze"]
    
    if categories is None:
        categories = ["words", "shapes"]
    
    dataset_dir = os.path.join(data_dir, "SpookyBenchDatasets")
    
    for corruption in corruption_types:
        print(f"\nCreating corrupted dataset: {corruption}")
        corr_dir = os.path.join(output_base, corruption)
        
        for category in categories:
            cat_dir = os.path.join(dataset_dir, category)
            if not os.path.exists(cat_dir):
                continue
            
            cat_output = os.path.join(corr_dir, category)
            
            video_files = sorted([
                f for f in os.listdir(cat_dir)
                if f.endswith(('.mp4', '.avi', '.webm'))
            ])
            if max_videos:
                video_files = video_files[:max_videos]
            
            for vf in tqdm(video_files, desc=f"  {corruption}/{category}"):
                video_path = os.path.join(cat_dir, vf)
                try:
                    create_corrupted_video(video_path, corruption, cat_output, max_frames)
                except Exception as e:
                    print(f"  Error: {vf}: {e}")
    
    print(f"\nCorrupted datasets saved to: {output_base}")


def main():
    parser = argparse.ArgumentParser(description="Temporal Dependency Score (TDS) Audit")
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Path to spooky_bench dataset directory")
    parser.add_argument("--output_dir", type=str, default="./tds_output",
                        help="Output directory")
    parser.add_argument("--corruptions", nargs="+",
                        default=["reverse", "shuffle", "fps_4x", "freeze"],
                        choices=list(CORRUPTION_FUNCTIONS.keys()),
                        help="Corruption types to apply")
    parser.add_argument("--categories", nargs="+", default=["words", "shapes"],
                        help="Categories to process")
    parser.add_argument("--max_frames", type=int, default=32)
    parser.add_argument("--max_videos", type=int, default=None)
    parser.add_argument("--create_only", action="store_true",
                        help="Only create corrupted datasets, don't evaluate")
    
    args = parser.parse_args()
    
    create_corrupted_dataset(
        data_dir=args.data_dir,
        output_base=args.output_dir,
        corruption_types=args.corruptions,
        categories=args.categories,
        max_frames=args.max_frames,
        max_videos=args.max_videos
    )
    
    if args.create_only:
        print("Corrupted datasets created. Run evaluate_spookybench.py on them to compute TDS.")


if __name__ == "__main__":
    main()
