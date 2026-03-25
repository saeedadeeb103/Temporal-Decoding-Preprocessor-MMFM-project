"""
Evaluate VLMs on SpookyBench with and without TDP preprocessing.

Baselines:
    B1: single random frame -> VLM
    B2: mean/median pooled frame -> VLM
    B3: native video VLM (feed video directly)
    P1: TDP decoded frame -> image VLM
"""

import os
import json
import argparse
import numpy as np
import cv2
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from datetime import datetime

from spookybench.tdp_pipeline import (
    load_video_frames,
    run_tdp_pipeline,
)


class VLMBackend:
    
    def __init__(self, model_name: str, device: str = "cuda"):
        self.model_name = model_name
        self.device = device
    
    def query_image(self, image: np.ndarray, prompt: str) -> str:
        raise NotImplementedError
    
    def query_video(self, frames: np.ndarray, prompt: str) -> str:
        raise NotImplementedError


class Qwen25VLBackend(VLMBackend):
    
    def __init__(self, model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct", device: str = "cuda"):
        super().__init__(model_name, device)
        self.model = None
        self.processor = None
        self._is_loaded = False
    
    def _load_model(self):
        if self._is_loaded and self.model is not None and self.processor is not None:
            return
        
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
        
        print(f"Loading {self.model_name}...")
        
        self.processor = AutoProcessor.from_pretrained(self.model_name)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_name,
            torch_dtype="auto",
            device_map="auto"
        )
        
        self._is_loaded = True
        print(f"Model loaded on {self.device}")
    
    def query_image(self, image: np.ndarray, prompt: str) -> str:
        self._load_model()
        import torch
        from PIL import Image
        
        if len(image.shape) == 3 and image.shape[2] == 3:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image_rgb = image
        pil_image = Image.fromarray(image_rgb)
        
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_image},
                    {"type": "text", "text": prompt}
                ]
            }
        ]
        
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        
        from qwen_vl_utils import process_vision_info
        image_inputs, video_inputs = process_vision_info(messages)
        
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt"
        ).to(self.model.device)
        
        with torch.no_grad():
            output_ids = self.model.generate(**inputs, max_new_tokens=256, do_sample=False)
        
        generated_ids = output_ids[:, inputs.input_ids.shape[1]:]
        response = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        
        return response.strip()
    
    def query_video(self, video_path: str, prompt: str) -> str:
        self._load_model()
        import torch
        
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": video_path, "max_pixels": 360 * 420, "fps": 1.0},
                    {"type": "text", "text": prompt}
                ]
            }
        ]
        
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        
        from qwen_vl_utils import process_vision_info
        image_inputs, video_inputs = process_vision_info(messages)
        
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt"
        ).to(self.model.device)
        
        with torch.no_grad():
            output_ids = self.model.generate(**inputs, max_new_tokens=256, do_sample=False)
        
        generated_ids = output_ids[:, inputs.input_ids.shape[1]:]
        response = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        
        return response.strip()


class LLaVANextBackend(VLMBackend):
    
    def __init__(self, model_name: str = "llava-hf/llava-v1.6-mistral-7b-hf", device: str = "cuda"):
        super().__init__(model_name, device)
        self.model = None
        self.processor = None
        self._is_loaded = False
    
    def _load_model(self):
        if self._is_loaded and self.model is not None and self.processor is not None:
            return
        
        from transformers import LlavaNextForConditionalGeneration, LlavaNextProcessor
        import torch
        
        print(f"Loading {self.model_name}...")
        
        self.processor = LlavaNextProcessor.from_pretrained(self.model_name)
        
        self.model = LlavaNextForConditionalGeneration.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
        ).to(self.device).eval()
        
        self._is_loaded = True
        print(f"Model loaded on {self.device}")
    
    def query_image(self, image: np.ndarray, prompt: str) -> str:
        self._load_model()
        import torch
        from PIL import Image
        
        if len(image.shape) == 3 and image.shape[2] == 3:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image_rgb = image
        pil_image = Image.fromarray(image_rgb).convert('RGB')
        
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt},
                ],
            },
        ]
        chat_prompt = self.processor.apply_chat_template(
            conversation, add_generation_prompt=True
        )
        inputs = self.processor(
            images=pil_image, text=chat_prompt, return_tensors="pt"
        ).to(self.device)
        
        with torch.no_grad():
            output_ids = self.model.generate(**inputs, max_new_tokens=256, do_sample=False)
        
        generated_ids = output_ids[:, inputs.input_ids.shape[1]:]
        response = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        
        return response.strip()


# prompts for TDP-decoded frames (binary mask images)
PROMPTS = {
    "words": (
        "This image shows black text on a white background. "
        "The text may appear thick, blobby, or slightly distorted — read it carefully. "
        "The text is a word or short phrase (1-4 words). "
        "Do NOT guess common phrases, read exactly what is written. "
        "Respond with ONLY the text you read on a single line, nothing else."
    ),
    "shapes": (
        "This image shows a silhouette of a geometric shape decoded from hidden video motion patterns. "
        "Which shape is it? Choose from: arrow, circle, cone, cross, cube, heart, house, "
        "parallelogram, pentagon, plus, rectangle, star, tree, triangle. "
        "Respond with just the shape name from the list above, nothing else."
    ),
    "objects": (
        "This image shows the silhouette of a common object or animal, decoded from hidden video motion patterns. "
        "What object or animal is this? Respond with just the name (one or two words), nothing else."
    ),
    "images": (
        "This image shows the silhouette of a common object or animal, decoded from hidden video motion patterns. "
        "What object or animal is this? Respond with just the name (one or two words), nothing else."
    ),
    "videos": (
        "This image was decoded from a video with content hidden in motion patterns. "
        "It shows a person, animal, vehicle, or activity. "
        "What do you see? Respond with a short label (1-3 words), nothing else."
    ),
}

# prompts for native video (B3) evaluation
PROMPTS_VIDEO = {
    "words": (
        "Watch this video carefully. The content is hidden in the temporal motion of noise patterns. "
        "Different pixel groups move in different directions, and this motion reveals a hidden word. "
        "What word is hidden in this video? Respond with just the word, nothing else."
    ),
    "shapes": (
        "Watch this video carefully. The content is hidden in the temporal motion of noise patterns. "
        "Different pixel groups move in different directions, and this motion reveals a hidden shape. "
        "What shape is hidden in this video? Respond with just the shape name."
    ),
    "objects": (
        "Watch this video carefully. The content is hidden in the temporal motion of noise patterns. "
        "Different pixel groups move in different directions, and this motion reveals a hidden object. "
        "What object is hidden in this video? Respond with just the object name."
    ),
    "videos": (
        "Watch this video carefully. The content is hidden in temporal motion patterns. "
        "Describe what you see being revealed by the motion. Be brief."
    ),
}

# prompts for single-frame baselines (B1, B2)
PROMPTS_SINGLE_FRAME = {
    "words": "What word or text do you see in this image? Respond with just the word.",
    "shapes": "What geometric shape do you see in this image? Respond with the shape name.",
    "objects": "What object do you see in this image? Respond with the object name.",
    "videos": "Describe what you see in this image. Be brief.",
}


import ast

def extract_ground_truth(metadata_csv: str) -> dict:
    """Load ground truth labels from metadata csv.
    Returns dict mapping video_filename -> list of acceptable labels."""
    df = pd.read_csv(metadata_csv)
    gt = {}
    for _, row in df.iterrows():
        filename = row.get("Path", row.get("filename", row.get("video", row.get("name", ""))))
        label = row.get("Label", row.get("label", row.get("ground_truth", row.get("answer", ""))))
        
        if pd.notna(filename) and pd.notna(label):
            filename_str = str(filename).strip()
            basename = os.path.basename(filename_str)
            
            label_str = str(label).strip().lower()
            try:
                parsed_labels = ast.literal_eval(label_str)
                if isinstance(parsed_labels, list):
                    labels = [str(l).strip().lower() for l in parsed_labels]
                else:
                    labels = [label_str]
            except (ValueError, SyntaxError):
                labels = [label_str]
                
            gt[basename] = labels
    return gt


SYNONYM_MAP = {
    "cross": ["plus", "x", "cross"],
    "plus": ["cross", "plus", "x"],
    "x": ["cross", "plus", "x"],
    "rectangle": ["quadrilateral", "rectangle", "square"],
    "quadrilateral": ["rectangle", "quadrilateral", "parallelogram"],
    "parallelogram": ["quadrilateral", "parallelogram"],
    "cone": ["triangle", "cone"],
    "bicycle": ["bike", "cycle", "bicycle"],
    "bike": ["bicycle", "bike", "cycle"],
    "airplane": ["plane", "airplane", "aeroplane"],
    "plane": ["airplane", "plane", "aeroplane"],
    "human": ["man", "woman", "person", "human"],
    "man": ["human", "person", "man"],
    "woman": ["human", "person", "woman"],
    "person": ["human", "man", "woman", "person"],
    "car": ["vehicle", "car", "automobile"],
    "vehicle": ["car", "vehicle", "automobile"],
}

def score_prediction(prediction: str, ground_truth) -> bool:
    """Score prediction against ground truth using exact, substring,
    synonym, and word-overlap matching."""
    if pd.isna(prediction) or not prediction:
        return False
        
    pred = str(prediction).strip().lower()
    # collapse newline-separated letters (e.g. "T\nH\nI\nS" -> "this")
    if '\n' in pred and all(len(w) <= 2 for w in pred.split('\n') if w.strip()):
        pred = pred.replace('\n', '')
    pred = ' '.join(pred.split())  # normalize whitespace
    
    if isinstance(ground_truth, str):
        gts = [ground_truth.strip().lower()]
    elif isinstance(ground_truth, list):
        gts = [str(g).strip().lower() for g in ground_truth]
    else:
        return False
    
    expanded_gts = set(gts)
    for g in gts:
        if g in SYNONYM_MAP:
            expanded_gts.update(SYNONYM_MAP[g])
    
    for gt in expanded_gts:
        if pred == gt:
            return True
        if gt in pred:
            return True
        if len(pred) >= 3 and pred in gt:
            return True
        # plural handling
        if pred.rstrip("s") == gt or pred == gt.rstrip("s"):
            return True
        if pred.rstrip("es") == gt or pred == gt.rstrip("es"):
            return True
        # word-overlap for multi-word phrases (>=50% of gt words present)
        gt_words = gt.split()
        if len(gt_words) >= 2:
            pred_words = set(pred.split())
            matching = sum(1 for w in gt_words if w in pred_words or
                           any(pw.startswith(w[:4]) for pw in pred_words if len(w) >= 4))
            if matching >= max(2, len(gt_words) * 0.5):
                return True
    
    return False


# maps logical category names to actual directory names in SpookyBench
CATEGORY_DIR_MAP = {"objects": "images"}

def _resolve_cat_dir(dataset_dir: str, category: str) -> str:
    dir_name = CATEGORY_DIR_MAP.get(category, category)
    return os.path.join(dataset_dir, dir_name)

_CORRUPTION_SUFFIXES = ("_reverse", "_shuffle", "_fps_4x", "_freeze")

def _lookup_gt(gt: dict, filename: str):
    """Look up ground truth, stripping TDS corruption suffixes if needed."""
    if filename in gt:
        return gt[filename]
    stem = os.path.splitext(filename)[0]
    ext = os.path.splitext(filename)[1]
    for suffix in _CORRUPTION_SUFFIXES:
        if stem.endswith(suffix):
            original = stem[:-len(suffix)] + ext
            if original in gt:
                return gt[original]
    return ""


def evaluate_baseline_single_frame(vlm: VLMBackend, data_dir: str, metadata_csv: str,
                                    categories: list, max_videos: int = None) -> dict:
    """B1: single random frame -> VLM."""
    gt = extract_ground_truth(metadata_csv) if metadata_csv else {}
    dataset_dir = os.path.join(data_dir, "SpookyBenchDatasets")
    results = {}
    
    for category in categories:
        cat_dir = _resolve_cat_dir(dataset_dir, category)
        if not os.path.exists(cat_dir):
            continue
        
        video_files = sorted([f for f in os.listdir(cat_dir) if f.endswith(('.mp4', '.avi', '.webm'))])
        if max_videos:
            video_files = video_files[:max_videos]
        
        cat_results = []
        for vf in tqdm(video_files, desc=f"B1 {category}"):
            video_path = os.path.join(cat_dir, vf)
            try:
                frames = load_video_frames(video_path, max_frames=1)
                prompt = PROMPTS_SINGLE_FRAME.get(category, PROMPTS_SINGLE_FRAME["words"])
                response = vlm.query_image(frames[0], prompt)
                
                ground_truth = _lookup_gt(gt, vf)
                correct = score_prediction(response, ground_truth) if ground_truth else None
                
                cat_results.append({
                    "video": vf,
                    "prediction": response,
                    "ground_truth": ground_truth,
                    "correct": correct
                })
            except Exception as e:
                cat_results.append({"video": vf, "error": str(e)})
        
        results[category] = cat_results
    
    return results


def evaluate_baseline_pooled(vlm: VLMBackend, data_dir: str, metadata_csv: str,
                              categories: list, pool_method: str = "mean",
                              max_videos: int = None) -> dict:
    """B2: mean/median pooled frame -> VLM."""
    gt = extract_ground_truth(metadata_csv) if metadata_csv else {}
    dataset_dir = os.path.join(data_dir, "SpookyBenchDatasets")
    results = {}
    
    for category in categories:
        cat_dir = _resolve_cat_dir(dataset_dir, category)
        if not os.path.exists(cat_dir):
            continue
        
        video_files = sorted([f for f in os.listdir(cat_dir) if f.endswith(('.mp4', '.avi', '.webm'))])
        if max_videos:
            video_files = video_files[:max_videos]
        
        cat_results = []
        for vf in tqdm(video_files, desc=f"B2-{pool_method} {category}"):
            video_path = os.path.join(cat_dir, vf)
            try:
                frames = load_video_frames(video_path, max_frames=32)
                if pool_method == "mean":
                    pooled = np.mean(frames, axis=0).astype(np.uint8)
                else:
                    pooled = np.median(frames, axis=0).astype(np.uint8)
                
                prompt = PROMPTS_SINGLE_FRAME.get(category, PROMPTS_SINGLE_FRAME["words"])
                response = vlm.query_image(pooled, prompt)
                
                ground_truth = _lookup_gt(gt, vf)
                correct = score_prediction(response, ground_truth) if ground_truth else None
                
                cat_results.append({
                    "video": vf,
                    "prediction": response,
                    "ground_truth": ground_truth,
                    "correct": correct
                })
            except Exception as e:
                cat_results.append({"video": vf, "error": str(e)})
        
        results[category] = cat_results
    
    return results


def evaluate_video_direct(vlm: VLMBackend, data_dir: str, metadata_csv: str,
                           categories: list, max_videos: int = None) -> dict:
    """B3: native video -> VLM."""
    gt = extract_ground_truth(metadata_csv) if metadata_csv else {}
    dataset_dir = os.path.join(data_dir, "SpookyBenchDatasets")
    results = {}
    
    for category in categories:
        cat_dir = _resolve_cat_dir(dataset_dir, category)
        if not os.path.exists(cat_dir):
            continue
        
        video_files = sorted([f for f in os.listdir(cat_dir) if f.endswith(('.mp4', '.avi', '.webm'))])
        if max_videos:
            video_files = video_files[:max_videos]
        
        cat_results = []
        for vf in tqdm(video_files, desc=f"B3-video {category}"):
            video_path = os.path.join(cat_dir, vf)
            try:
                prompt = PROMPTS_VIDEO.get(category, PROMPTS_VIDEO["words"])
                response = vlm.query_video(video_path, prompt)
                
                ground_truth = _lookup_gt(gt, vf)
                correct = score_prediction(response, ground_truth) if ground_truth else None
                
                cat_results.append({
                    "video": vf,
                    "prediction": response,
                    "ground_truth": ground_truth,
                    "correct": correct
                })
            except Exception as e:
                cat_results.append({"video": vf, "error": str(e)})
        
        results[category] = cat_results
    
    return results


def evaluate_tdp(vlm: VLMBackend, data_dir: str, metadata_csv: str,
                  categories: list, tdp_output_dir: str = None,
                  flow_method: str = "farneback", k: int = 2,
                  max_frames: int = 32, decode_style: str = "binary",
                  device: str = "cpu",
                  max_videos: int = None) -> dict:
    """P1: TDP decoded frame -> image VLM."""
    gt = extract_ground_truth(metadata_csv) if metadata_csv else {}
    dataset_dir = os.path.join(data_dir, "SpookyBenchDatasets")
    
    if tdp_output_dir is None:
        tdp_output_dir = os.path.join(data_dir, "tdp_decoded")
    
    results = {}
    
    for category in categories:
        cat_dir = _resolve_cat_dir(dataset_dir, category)
        if not os.path.exists(cat_dir):
            continue
        
        dir_name = CATEGORY_DIR_MAP.get(category, category)
        cat_output = os.path.join(tdp_output_dir, dir_name)
        
        video_files = sorted([f for f in os.listdir(cat_dir) if f.endswith(('.mp4', '.avi', '.webm'))])
        if max_videos:
            video_files = video_files[:max_videos]
        
        cat_max_frames = max_frames
        if category in ("videos", "words"):
            cat_max_frames = max(max_frames, 64)
        
        cat_results = []
        for vf in tqdm(video_files, desc=f"P1-TDP {category}"):
            video_path = os.path.join(cat_dir, vf)
            
            # use cached decoded frame if available
            decoded_path = os.path.join(cat_output, f"{Path(vf).stem}_decoded.png")
            
            try:
                if os.path.exists(decoded_path):
                    decoded_frame = cv2.imread(decoded_path)
                else:  # run TDP on the fly
                    tdp_result = run_tdp_pipeline(
                        video_path=video_path,
                        flow_method=flow_method,
                        category=category,
                        decode_style=decode_style,
                        k=k,
                        max_frames=cat_max_frames,
                        device=device,
                        output_dir=cat_output
                    )
                    decoded_frame = tdp_result["decoded_frame"]
                
                prompt = PROMPTS.get(category, PROMPTS["words"])
                response = vlm.query_image(decoded_frame, prompt)
                
                ground_truth = _lookup_gt(gt, vf)
                correct = score_prediction(response, ground_truth) if ground_truth else None
                
                cat_results.append({
                    "video": vf,
                    "prediction": response,
                    "ground_truth": ground_truth,
                    "correct": correct
                })
            except Exception as e:
                cat_results.append({"video": vf, "error": str(e)})
        
        results[category] = cat_results
    
    return results


def compute_accuracy(results: dict) -> dict:
    summary = {}
    total_correct = 0
    total_count = 0
    
    for category, entries in results.items():
        valid = [e for e in entries if "error" not in e and e.get("correct") is not None]
        correct = sum(1 for e in valid if e["correct"])
        count = len(valid)
        
        acc = correct / count if count > 0 else 0.0
        summary[category] = {
            "accuracy": acc,
            "correct": correct,
            "total": count,
            "errors": len(entries) - len(valid)
        }
        total_correct += correct
        total_count += count
    
    summary["overall"] = {
        "accuracy": total_correct / total_count if total_count > 0 else 0.0,
        "correct": total_correct,
        "total": total_count
    }
    
    return summary


def print_results_table(all_results: dict):
    from tabulate import tabulate
    
    headers = ["Method"]
    categories = set()
    for method_results in all_results.values():
        categories.update(method_results.keys())
    categories.discard("overall")
    categories = sorted(categories)
    headers.extend(categories)
    headers.append("Overall")
    
    rows = []
    for method_name, summary in all_results.items():
        row = [method_name]
        for cat in categories:
            if cat in summary:
                acc = summary[cat]["accuracy"]
                row.append(f"{acc:.1%} ({summary[cat]['correct']}/{summary[cat]['total']})")
            else:
                row.append("N/A")
        if "overall" in summary:
            ov = summary["overall"]
            row.append(f"{ov['accuracy']:.1%} ({ov['correct']}/{ov['total']})")
        else:
            row.append("N/A")
        rows.append(row)
    
    print("\n" + tabulate(rows, headers=headers, tablefmt="grid"))


def main():
    parser = argparse.ArgumentParser(description="Evaluate VLMs on SpookyBench")
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Path to spooky_bench dataset directory")
    parser.add_argument("--metadata_csv", type=str, default=None,
                        help="Path to metadata.csv with ground truth labels")
    parser.add_argument("--output_dir", type=str, default="./eval_results",
                        help="Output directory for results")
    parser.add_argument("--categories", nargs="+", default=["words", "shapes", "objects", "videos"],
                        choices=["words", "shapes", "objects", "videos"],
                        help="Categories to evaluate")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct",
                        help="VLM model name or shorthand (qwen-3b, qwen-7b, llava)")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device for inference")
    parser.add_argument("--max_videos", type=int, default=None,
                        help="Max videos per category (for testing)")
    parser.add_argument("--baselines", nargs="+",
                        default=["B1", "B2-mean", "B2-median", "B3", "P1-TDP"],
                        help="Which baselines/methods to run")
    parser.add_argument("--flow_method", type=str, default="farneback",
                        choices=["raft", "farneback", "frame_diff"],
                        help="Optical flow method for TDP")
    parser.add_argument("--tdp_output", type=str, default=None,
                        help="Pre-computed TDP output directory")
    parser.add_argument("--decode_style", type=str, default="binary",
                        choices=["binary", "grayscale"],
                        help="Decoded frame style: binary (black/white) or grayscale")
    
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    
    MODEL_SHORTHANDS = {
        "qwen-3b": "Qwen/Qwen2.5-VL-3B-Instruct",
        "qwen-7b": "Qwen/Qwen2.5-VL-7B-Instruct",
        "llava": "llava-hf/llava-v1.6-mistral-7b-hf",
    }
    if args.model in MODEL_SHORTHANDS:
        args.model = MODEL_SHORTHANDS[args.model]
    
    if args.metadata_csv is None:
        possible1 = os.path.join(args.data_dir, "metadata.csv")
        possible2 = os.path.join(args.data_dir, "spookybench_metadata.csv")
        possible3 = os.path.join(args.data_dir, "SpookyBenchDatasets", "spookybench_metadata.csv")
        if os.path.exists(possible1):
            args.metadata_csv = possible1
        elif os.path.exists(possible2):
            args.metadata_csv = possible2
        elif os.path.exists(possible3):
            args.metadata_csv = possible3
        else:
            print(f"Warning: No metadata CSV found in {args.data_dir}")
    
    if "llava" in args.model.lower():
        vlm = LLaVANextBackend(model_name=args.model, device=args.device)
    else:
        vlm = Qwen25VLBackend(model_name=args.model, device=args.device)
    
    all_summaries = {}
    all_raw = {}
    
    if "B1" in args.baselines:
        print("\n" + "=" * 60)
        print("Running Baseline B1: Single Random Frame → VLM")
        print("=" * 60)
        raw = evaluate_baseline_single_frame(vlm, args.data_dir, args.metadata_csv,
                                              args.categories, args.max_videos)
        all_summaries["B1: Single Frame"] = compute_accuracy(raw)
        all_raw["B1"] = raw
    
    if "B2-mean" in args.baselines:
        print("\n" + "=" * 60)
        print("Running Baseline B2: Mean Pooled Frame → VLM")
        print("=" * 60)
        raw = evaluate_baseline_pooled(vlm, args.data_dir, args.metadata_csv,
                                        args.categories, "mean", args.max_videos)
        all_summaries["B2: Mean Pool"] = compute_accuracy(raw)
        all_raw["B2-mean"] = raw
    
    if "B2-median" in args.baselines:
        print("\n" + "=" * 60)
        print("Running Baseline B2: Median Pooled Frame → VLM")
        print("=" * 60)
        raw = evaluate_baseline_pooled(vlm, args.data_dir, args.metadata_csv,
                                        args.categories, "median", args.max_videos)
        all_summaries["B2: Median Pool"] = compute_accuracy(raw)
        all_raw["B2-median"] = raw
    
    if "B3" in args.baselines:
        print("\n" + "=" * 60)
        print("Running Baseline B3: Native Video → VLM")
        print("=" * 60)
        raw = evaluate_video_direct(vlm, args.data_dir, args.metadata_csv,
                                     args.categories, args.max_videos)
        all_summaries["B3: Native Video"] = compute_accuracy(raw)
        all_raw["B3"] = raw
    
    if "P1-TDP" in args.baselines:
        print("\n" + "=" * 60)
        print("Running Proposed P1: TDP Decoded Frame → Image VLM")
        print("=" * 60)
        raw = evaluate_tdp(vlm, args.data_dir, args.metadata_csv,
                            args.categories, args.tdp_output,
                            args.flow_method, decode_style=args.decode_style,
                            device=args.device,
                            max_videos=args.max_videos)
        all_summaries["P1: TDP + VLM"] = compute_accuracy(raw)
        all_raw["P1-TDP"] = raw
    
    print_results_table(all_summaries)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = os.path.join(args.output_dir, f"results_{timestamp}.json")
    with open(results_file, "w") as f:
        json.dump({
            "summaries": all_summaries,
            "raw_results": all_raw,
            "config": vars(args)
        }, f, indent=2, default=str)
    
    print(f"\nResults saved to: {results_file}")


if __name__ == "__main__":
    main()
