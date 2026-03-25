"""Ablation experiment runner for TDP pipeline hyperparameters."""

import os
import json
import argparse
import itertools
from datetime import datetime
from tqdm import tqdm

from spookybench.tdp_pipeline import process_spookybench


def run_ablations(
    data_dir: str,
    output_base: str,
    categories: list = None,
    max_videos: int = None,
    device: str = "cpu"
):
    if categories is None:
        categories = ["words", "shapes"]
    
    ablation_configs = {
        "flow_method": [
            {"flow_method": "farneback", "clustering": "kmeans", "k": 2, "max_frames": 32},
            {"flow_method": "raft", "clustering": "kmeans", "k": 2, "max_frames": 32},
            {"flow_method": "frame_diff", "clustering": "diff_cluster", "k": 2, "max_frames": 32},
        ],
        "num_clusters": [
            {"flow_method": "farneback", "clustering": "kmeans", "k": 2, "max_frames": 32},
            {"flow_method": "farneback", "clustering": "kmeans", "k": 3, "max_frames": 32},
            {"flow_method": "farneback", "clustering": "kmeans", "k": 4, "max_frames": 32},
        ],
        "num_frames": [
            {"flow_method": "farneback", "clustering": "kmeans", "k": 2, "max_frames": 8},
            {"flow_method": "farneback", "clustering": "kmeans", "k": 2, "max_frames": 16},
            {"flow_method": "farneback", "clustering": "kmeans", "k": 2, "max_frames": 32},
            {"flow_method": "farneback", "clustering": "kmeans", "k": 2, "max_frames": 64},
        ],
        "clustering_method": [
            {"flow_method": "farneback", "clustering": "kmeans", "k": 2, "max_frames": 32},
            {"flow_method": "farneback", "clustering": "direction", "k": 2, "max_frames": 32},
        ],
    }
    
    all_results = {}
    
    for ablation_name, configs in ablation_configs.items():
        print(f"\n{'=' * 60}")
        print(f"Ablation: {ablation_name}")
        print(f"{'=' * 60}")
        
        ablation_results = []
        
        for config in configs:
            config_name = "_".join(f"{k}={v}" for k, v in config.items())
            print(f"\n  Config: {config_name}")
            
            ablation_output = os.path.join(output_base, ablation_name, config_name)
            
            try:
                results = process_spookybench(
                    data_dir=data_dir,
                    output_dir=ablation_output,
                    categories=categories,
                    flow_method=config["flow_method"],
                    clustering_method=config["clustering"],
                    k=config["k"],
                    max_frames=config["max_frames"],
                    device=device,
                    max_videos=max_videos
                )
                
                successful = [r for r in results if "error" not in r]
                avg_magnitude = sum(
                    r.get("flow_stats", {}).get("mean_magnitude", 0) for r in successful
                ) / max(len(successful), 1)
                
                ablation_results.append({
                    "config": config,
                    "config_name": config_name,
                    "num_processed": len(successful),
                    "num_errors": len(results) - len(successful),
                    "avg_flow_magnitude": avg_magnitude,
                })
            except Exception as e:
                print(f"  Error: {e}")
                ablation_results.append({
                    "config": config,
                    "config_name": config_name,
                    "error": str(e)
                })
        
        all_results[ablation_name] = ablation_results
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = os.path.join(output_base, f"ablation_results_{timestamp}.json")
    os.makedirs(output_base, exist_ok=True)
    with open(results_file, "w") as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\nAblation results saved to: {results_file}")
    return all_results


def main():
    parser = argparse.ArgumentParser(description="TDP Ablation Experiments")
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Path to spooky_bench dataset directory")
    parser.add_argument("--output_dir", type=str, default="./ablations",
                        help="Output directory for ablation results")
    parser.add_argument("--categories", nargs="+", default=["words", "shapes"],
                        help="Categories to test")
    parser.add_argument("--max_videos", type=int, default=5,
                        help="Max videos per category for ablations")
    parser.add_argument("--device", type=str, default="cpu",
                        help="Device for RAFT")
    
    args = parser.parse_args()
    
    run_ablations(
        data_dir=args.data_dir,
        output_base=args.output_dir,
        categories=args.categories,
        max_videos=args.max_videos,
        device=args.device
    )


if __name__ == "__main__":
    main()
