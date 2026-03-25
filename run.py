"""Hydra entry point for SpookyBench evaluation pipeline."""

import os
import json
from datetime import datetime

import hydra
from omegaconf import DictConfig, OmegaConf

from spookybench.seed import set_seed
from spookybench.evaluate import (
    Qwen25VLBackend,
    LLaVANextBackend,
    evaluate_baseline_single_frame,
    evaluate_baseline_pooled,
    evaluate_video_direct,
    evaluate_tdp,
    compute_accuracy,
    print_results_table,
)


@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:
    set_seed(cfg.seed)
    print(OmegaConf.to_yaml(cfg))

    data_dir = cfg.data.data_dir
    metadata_csv = cfg.data.metadata_csv
    output_dir = cfg.output.dir
    os.makedirs(output_dir, exist_ok=True)

    model_id = cfg.model.hf_id
    device = cfg.evaluation.device
    categories = list(cfg.evaluation.categories)
    baselines = list(cfg.evaluation.baselines)
    max_videos = cfg.evaluation.get("max_videos", None)

    flow_method = cfg.tdp.flow_method
    decode_style = cfg.tdp.decode_style

    tdp_output = os.path.join("tdp_output_v10")

    if "llava" in model_id.lower():
        vlm = LLaVANextBackend(model_name=model_id, device=device)
    else:
        vlm = Qwen25VLBackend(model_name=model_id, device=device)

    all_summaries = {}
    all_raw = {}

    if "B1" in baselines:
        print("\n" + "=" * 60)
        print("B1: single random frame")
        print("=" * 60)
        raw = evaluate_baseline_single_frame(vlm, data_dir, metadata_csv,
                                              categories, max_videos)
        all_summaries["B1: Single Frame"] = compute_accuracy(raw)
        all_raw["B1"] = raw

    if "B2-mean" in baselines:
        print("\n" + "=" * 60)
        print("B2: mean pooled frame")
        print("=" * 60)
        raw = evaluate_baseline_pooled(vlm, data_dir, metadata_csv,
                                        categories, "mean", max_videos)
        all_summaries["B2: Mean Pool"] = compute_accuracy(raw)
        all_raw["B2-mean"] = raw

    if "B2-median" in baselines:
        print("\n" + "=" * 60)
        print("B2: median pooled frame")
        print("=" * 60)
        raw = evaluate_baseline_pooled(vlm, data_dir, metadata_csv,
                                        categories, "median", max_videos)
        all_summaries["B2: Median Pool"] = compute_accuracy(raw)
        all_raw["B2-median"] = raw

    if "B3" in baselines:
        print("\n" + "=" * 60)
        print("B3: native video")
        print("=" * 60)
        raw = evaluate_video_direct(vlm, data_dir, metadata_csv,
                                     categories, max_videos)
        all_summaries["B3: Native Video"] = compute_accuracy(raw)
        all_raw["B3"] = raw

    if "P1-TDP" in baselines:
        print("\n" + "=" * 60)
        print("P1: TDP decoded frame")
        print("=" * 60)
        raw = evaluate_tdp(vlm, data_dir, metadata_csv,
                            categories, tdp_output,
                            flow_method, decode_style=decode_style,
                            device=device,
                            max_videos=max_videos)
        all_summaries["P1: TDP + VLM"] = compute_accuracy(raw)
        all_raw["P1-TDP"] = raw

    print_results_table(all_summaries)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = os.path.join(output_dir, f"results_{timestamp}.json")
    with open(results_file, "w") as f:
        json.dump({
            "summaries": all_summaries,
            "raw_results": all_raw,
            "config": OmegaConf.to_container(cfg, resolve=True),
        }, f, indent=2, default=str)

    print(f"\nresults saved to: {results_file}")


if __name__ == "__main__":
    main()
