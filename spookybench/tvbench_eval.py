"""
Evaluate B3 (native video) and P1 (TDP decoded frame) on TVBench MC video QA.

videos are pulled from Hugging Face (FunAILab/TVBench): run with --prepare_videos
once to download and extract zips under --tvbench_root.

the action antonym task is omitted here (no video zip on HF; needs NTU RGB+D per
the dataset card). Egocentric Sequence uses nested zips (1.1--5.5).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import zipfile
from datetime import datetime
from pathlib import Path

from tqdm import tqdm

# tasks with a single video/{task}.zip on Hugging Face
TVBENCH_SIMPLE_TASKS = [
    "action_count",
    "action_localization",
    "action_sequence",
    "moving_direction",
    "object_count",
    "object_shuffle",
    "scene_transition",
    "unexpected_action",
]
EGOCENTRIC_TASK = "egocentric_sequence"
SKIPPED_NO_ZIP = "action_antonym"


def _repo_video_zip(task: str) -> str:
    return f"video/{task}.zip"


def _egocentric_zip_paths() -> list[str]:
    return [
        f"video/egocentric_sequence/{a}.{b}.zip"
        for a in range(1, 6)
        for b in range(1, 6)
    ]


def prepare_tvbench_videos(
    root: str,
    *,
    simple_tasks: list[str] | None = None,
    include_egocentric: bool = True,
) -> None:
    from huggingface_hub import hf_hub_download

    os.makedirs(root, exist_ok=True)
    tasks = simple_tasks or TVBENCH_SIMPLE_TASKS
    for task in tasks:
        marker = os.path.join(root, task, ".extracted_ok")
        subdir = os.path.join(root, task)
        if os.path.isfile(marker):
            continue
        rel = _repo_video_zip(task)
        zpath = hf_hub_download(
            repo_id="FunAILab/TVBench",
            repo_type="dataset",
            filename=rel,
        )
        with zipfile.ZipFile(zpath, "r") as zf:
            zf.extractall(root)
        Path(marker).touch()

    if include_egocentric:
        eg_dir = os.path.join(root, EGOCENTRIC_TASK)
        marker = os.path.join(eg_dir, ".extracted_ok")
        if os.path.isfile(marker):
            return
        os.makedirs(eg_dir, exist_ok=True)
        for rel in tqdm(_egocentric_zip_paths(), desc="egocentric zips"):
            zpath = hf_hub_download(
                repo_id="FunAILab/TVBench",
                repo_type="dataset",
                filename=rel,
            )
            with zipfile.ZipFile(zpath, "r") as zf:
                zf.extractall(eg_dir)
        Path(marker).touch()


def resolve_video_path(task: str, video_field: str, root: str) -> str:
    vf = video_field.replace("\\", "/")
    if task == EGOCENTRIC_TASK:
        return os.path.join(root, EGOCENTRIC_TASK, vf)
    return os.path.join(root, task, vf)


def build_mcq_prompt(question: str, candidates: list[str]) -> str:
    lines = [question.strip(), "", "Options:"]
    for i, c in enumerate(candidates):
        letter = chr(ord("A") + i)
        lines.append(f"{letter}. {c}")
    lines.append("")
    lines.append("Respond with only the correct option letter (A, B, C, or D).")
    return "\n".join(lines)


def score_mcq(response: str, candidates: list[str], answer: str) -> bool:
    truth = answer.strip()
    r = response.strip()
    m = re.search(r"\b([A-Da-d])\b", r)
    if m:
        idx = ord(m.group(1).upper()) - ord("A")
        if 0 <= idx < len(candidates):
            return candidates[idx].strip() == truth
    r_low = r.lower()
    truth_low = truth.lower()
    if r_low == truth_low:
        return True
    mentioned = [c for c in candidates if c.lower() in r_low]
    if len(mentioned) == 1 and mentioned[0].strip() == truth:
        return True
    for c in candidates:
        if r_low == c.lower():
            return c.strip() == truth
    if truth_low in r_low and len(truth_low) >= 2:
        if sum(1 for c in candidates if c.lower() in r_low) == 1:
            return truth_low in r_low
    return False


MODEL_SHORTHANDS = {
    "qwen-3b": "Qwen/Qwen2.5-VL-3B-Instruct",
    "qwen-7b": "Qwen/Qwen2.5-VL-7B-Instruct",
    "llava": "llava-hf/llava-v1.6-mistral-7b-hf",
}


def _make_vlm(model: str, device: str):
    from spookybench.evaluate import Qwen25VLBackend, LLaVANextBackend

    mid = MODEL_SHORTHANDS.get(model, model)
    if "llava" in mid.lower():
        return LLaVANextBackend(model_name=mid, device=device)
    return Qwen25VLBackend(model_name=mid, device=device)


def run_tvbench(
    *,
    tvbench_root: str,
    tasks: list[str],
    methods: list[str],
    model: str,
    device: str,
    max_samples: int | None,
    tdp_category: str,
    flow_method: str,
    decode_style: str,
    tdp_device: str,
) -> dict:
    from datasets import load_dataset

    from spookybench.tdp_pipeline import run_tdp_pipeline

    methods = list(methods)
    mid = MODEL_SHORTHANDS.get(model, model)
    if "llava" in mid.lower() and "B3" in methods:
        print("Note: B3 skipped for LLaVA (image-only); use Qwen for native-video baseline.")
        methods = [m for m in methods if m != "B3"]

    vlm = _make_vlm(model, device)
    results: dict = {
        "tasks": {},
        "meta": {
            "model": model,
            "methods_used": methods,
            "b3": "native video (full clip)",
            "p1": "TDP single decoded frame -> query_image",
            "tdp_category": tdp_category,
            "flow_method": flow_method,
            "decode_style": decode_style,
            "tdp_device": tdp_device,
        },
    }

    for task in tasks:
        if task == SKIPPED_NO_ZIP:
            continue
        ds = load_dataset("FunAILab/TVBench", task, split="train")
        indices = range(len(ds))
        if max_samples is not None:
            indices = range(min(max_samples, len(ds)))

        task_rows = []
        correct_b3 = 0
        correct_p1 = 0
        n_b3 = 0
        n_p1 = 0

        for i in tqdm(indices, desc=task):
            row = ds[i]
            vpath = resolve_video_path(task, row["video"], tvbench_root)
            if not os.path.isfile(vpath):
                task_rows.append(
                    {
                        "index": i,
                        "video": row["video"],
                        "error": f"missing_file:{vpath}",
                    }
                )
                continue

            prompt = build_mcq_prompt(row["question"], row["candidates"])
            truth = row["answer"]
            rec: dict = {"index": i, "video": row["video"], "answer": truth}

            if "B3" in methods:
                try:
                    pred = vlm.query_video(vpath, prompt)
                    rec["pred_b3"] = pred
                    ok = score_mcq(pred, row["candidates"], truth)
                    rec["correct_b3"] = ok
                    n_b3 += 1
                    correct_b3 += int(ok)
                except Exception as e:
                    rec["error_b3"] = str(e)

            if "P1" in methods:
                try:
                    tdp = run_tdp_pipeline(
                        video_path=vpath,
                        flow_method=flow_method,
                        category=tdp_category,
                        decode_style=decode_style,
                        k=2,
                        max_frames=32,
                        device=tdp_device,
                        output_dir=None,
                    )
                    dec = tdp["decoded_frame"]
                    pred = vlm.query_image(dec, prompt)
                    rec["pred_p1"] = pred
                    ok = score_mcq(pred, row["candidates"], truth)
                    rec["correct_p1"] = ok
                    n_p1 += 1
                    correct_p1 += int(ok)
                except Exception as e:
                    rec["error_p1"] = str(e)

            task_rows.append(rec)

        summary = {
            "n_samples": len(indices),
            "b3_acc": correct_b3 / n_b3 if n_b3 else None,
            "p1_acc": correct_p1 / n_p1 if n_p1 else None,
            "n_b3": n_b3,
            "n_p1": n_p1,
        }
        results["tasks"][task] = {"summary": summary, "rows": task_rows}

    return results


def main() -> None:
    p = argparse.ArgumentParser(description="TVBench B3 vs P1 evaluation")
    p.add_argument(
        "--tvbench_root",
        type=str,
        default=os.environ.get("TVBENCH_ROOT", "data/tvbench_videos"),
        help="Directory with extracted task folders (see --prepare_videos)",
    )
    p.add_argument(
        "--prepare_videos",
        action="store_true",
        help="Download and extract TVBench videos from Hugging Face into --tvbench_root",
    )
    p.add_argument(
        "--no_egocentric",
        action="store_true",
        help="Skip egocentric_sequence (25 extra zips)",
    )
    p.add_argument(
        "--tasks",
        nargs="+",
        default=["action_count"],
        help=f"Subset of tasks. Available simple: {TVBENCH_SIMPLE_TASKS}. "
        f"Also: {EGOCENTRIC_TASK}. Skipped: {SKIPPED_NO_ZIP} (no HF zip).",
    )
    p.add_argument("--methods", nargs="+", default=["B3", "P1"])
    p.add_argument("--model", type=str, default="qwen-7b")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--tdp_device", type=str, default=None, help="CPU or cuda for TDP")
    p.add_argument(
        "--tdp_category",
        type=str,
        default="objects",
        help="SpookyBench-style category for TDP hyperparameters (objects|shapes|videos|words)",
    )
    p.add_argument("--flow_method", type=str, default="farneback")
    p.add_argument("--decode_style", type=str, default="binary")
    p.add_argument("--max_samples", type=int, default=None)
    p.add_argument("--output_json", type=str, default=None)

    args = p.parse_args()
    tdp_dev = args.tdp_device or args.device

    if args.prepare_videos:
        prepare_tvbench_videos(
            args.tvbench_root,
            include_egocentric=not args.no_egocentric,
        )
        print(f"Videos ready under {args.tvbench_root}")
        return

    out = run_tvbench(
        tvbench_root=args.tvbench_root,
        tasks=args.tasks,
        methods=args.methods,
        model=args.model,
        device=args.device,
        max_samples=args.max_samples,
        tdp_category=args.tdp_category,
        flow_method=args.flow_method,
        decode_style=args.decode_style,
        tdp_device=tdp_dev,
    )

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = args.output_json or os.path.join(
        "outputs", "tvbench", f"tvbench_{ts}.json"
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, default=str)

    print(json.dumps({k: v["summary"] for k, v in out["tasks"].items()}, indent=2))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
