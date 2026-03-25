"""
Temporal Decoding Preprocessor (TDP) pipeline.

Training-free module that converts temporal-only visual information
into static decoded frames consumable by any image VLM.

Steps:
    1. motion estimation: dense optical flow (RAFT / Farneback)
    2. motion clustering: k-means on flow vectors (fg/bg separation)
    3. temporal aggregation: per-cluster pixel aggregation -> decoded frame
"""

import os
import argparse
import json
import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm
from sklearn.cluster import KMeans

import torch
import torchvision.transforms.functional as F

def load_video_frames(video_path: str, max_frames: int = 32, target_size: tuple = (480, 480)) -> np.ndarray:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        all_frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            all_frames.append(frame)
        cap.release()
        total_frames = len(all_frames)
        if total_frames == 0:
            raise ValueError(f"Empty video: {video_path}")
        if total_frames > max_frames:
            indices = np.linspace(0, total_frames - 1, max_frames, dtype=int)
            all_frames = [all_frames[i] for i in indices]
        frames = np.stack([cv2.resize(f, (target_size[1], target_size[0])) for f in all_frames])
        return frames
    
    if total_frames > max_frames:
        indices = np.linspace(0, total_frames - 1, max_frames, dtype=int)
    else:
        indices = np.arange(total_frames)
    
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frame = cv2.resize(frame, (target_size[1], target_size[0]))
            frames.append(frame)
    cap.release()
    
    if len(frames) == 0:
        raise ValueError(f"No frames read from: {video_path}")
    
    return np.stack(frames)


def compute_optical_flow_raft(frames: np.ndarray, device: str = "cpu") -> np.ndarray:
    from torchvision.models.optical_flow import raft_small, Raft_Small_Weights
    
    weights = Raft_Small_Weights.DEFAULT
    model = raft_small(weights=weights).to(device).eval()
    transforms = weights.transforms()
    
    flows = []
    for i in tqdm(range(len(frames) - 1), desc="RAFT flow", leave=False):
        img1 = torch.from_numpy(frames[i][:, :, ::-1].copy()).permute(2, 0, 1).float()
        img2 = torch.from_numpy(frames[i + 1][:, :, ::-1].copy()).permute(2, 0, 1).float()
        
        img1_t, img2_t = transforms(img1, img2)
        img1_t = img1_t.unsqueeze(0).to(device)
        img2_t = img2_t.unsqueeze(0).to(device)
        
        with torch.no_grad():
            flow_predictions = model(img1_t, img2_t)
            flow = flow_predictions[-1].squeeze(0).cpu().numpy()
        
        flows.append(flow.transpose(1, 2, 0))  # -> (H, W, 2)
    
    return np.stack(flows)


def compute_optical_flow_farneback(frames: np.ndarray, num_pairs: int = 8) -> np.ndarray:
    T = len(frames)
    if T <= 2:
        pair_indices = [0]
    else:
        num_pairs = min(num_pairs, T - 1)
        pair_indices = np.linspace(0, T - 2, num_pairs, dtype=int)
        pair_indices = sorted(set(pair_indices))
    
    flows = []
    for idx in pair_indices:
        gray1 = cv2.cvtColor(frames[idx], cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frames[idx + 1], cv2.COLOR_BGR2GRAY)
        
        flow = cv2.calcOpticalFlowFarneback(
            gray1, gray2, None,
            pyr_scale=0.5, levels=5, winsize=5,
            iterations=5, poly_n=5, poly_sigma=1.1, flags=0
        )
        flows.append(flow)
    
    return np.stack(flows)


def compute_frame_differencing(frames: np.ndarray) -> np.ndarray:
    diffs = []
    for i in range(len(frames) - 1):
        gray1 = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY).astype(np.float32)
        gray2 = cv2.cvtColor(frames[i + 1], cv2.COLOR_BGR2GRAY).astype(np.float32)
        diff = np.abs(gray2 - gray1)
        diffs.append(diff)
    return np.stack(diffs)


def cluster_motion_vectors(flows: np.ndarray, k: int = 2) -> np.ndarray:
    avg_flow = np.mean(flows, axis=0)
    H, W, C = avg_flow.shape
    
    flow_vectors = avg_flow.reshape(-1, 2)
    magnitudes = np.linalg.norm(flow_vectors, axis=1)
    
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(flow_vectors)
    
    mask = labels.reshape(H, W).astype(np.uint8)
    
    # assign the larger cluster as background (label 0)
    counts = np.bincount(mask.flatten())
    bg_label = np.argmax(counts)
    
    if bg_label == 1:
        mask = 1 - mask
        
    return mask


def cluster_by_flow_direction(flows: np.ndarray, threshold_percentile: float = 50) -> np.ndarray:
    avg_flow = np.mean(flows, axis=0)
    dx = avg_flow[:, :, 0]
    mask = (dx > 0).astype(np.int32)
    
    return mask


def cluster_frame_differences(diffs: np.ndarray, k: int = 2) -> np.ndarray:
    temporal_variance = np.var(diffs, axis=0)
    H, W = temporal_variance.shape
    features = temporal_variance.reshape(-1, 1)
    
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(features)
    
    return labels.reshape(H, W)


def decode_temporal_content(frames: np.ndarray, mask: np.ndarray, method: str = "median",
                            category: str = "words", decode_style: str = "binary") -> np.ndarray:
    T, H, W, C = frames.shape
    
    if method == "median":
        temporal_agg = np.median(frames, axis=0).astype(np.uint8)
    elif method == "mean":
        temporal_agg = np.mean(frames, axis=0).astype(np.uint8)
    
    # adaptive morphological cleanup per category
    mask_u8 = mask.astype(np.uint8)
    clean_mask = cv2.medianBlur(mask_u8, 3)
    
    if category == "words":
        close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_CLOSE, close_kernel, iterations=1)
    elif category == "shapes":
        close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_CLOSE, close_kernel, iterations=2)
        clean_mask = cv2.GaussianBlur(clean_mask * 255, (5, 5), 0)
        clean_mask = (clean_mask > 127).astype(np.uint8)
    elif category in ("objects", "images"):
        close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_CLOSE, close_kernel, iterations=3)
        clean_mask = cv2.GaussianBlur(clean_mask * 255, (7, 7), 0)
        clean_mask = (clean_mask > 127).astype(np.uint8)
    elif category == "videos":
        close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_CLOSE, close_kernel, iterations=2)
        clean_mask = cv2.GaussianBlur(clean_mask * 255, (5, 5), 0)
        clean_mask = (clean_mask > 127).astype(np.uint8)
    else:
        dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        clean_mask = cv2.dilate(clean_mask, dilate_kernel, iterations=1)
    
    # remove small connected components (< 0.5% of image area)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(clean_mask, connectivity=8)
    if num_labels > 1:
        min_area = H * W * 0.005
        filtered_mask = np.zeros_like(clean_mask)
        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] >= min_area:
                filtered_mask[labels == i] = 1
        if np.sum(filtered_mask) > H * W * 0.01:
            clean_mask = filtered_mask
    
    mask_3c = np.stack([clean_mask] * 3, axis=-1)
    
    if decode_style == "grayscale":
        gray_agg = cv2.cvtColor(temporal_agg, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray_agg)
        enhanced_3c = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
        bg_color = np.full_like(enhanced_3c, 255)
        decoded = np.where(mask_3c == 1, enhanced_3c, bg_color).astype(np.uint8)
    else:
        fg_color = np.full_like(temporal_agg, 0)
        bg_color = np.full_like(temporal_agg, 255)
        decoded = np.where(mask_3c == 1, fg_color, bg_color).astype(np.uint8)
    
    return decoded


def decode_with_temporal_alignment(frames: np.ndarray, flows: np.ndarray, mask: np.ndarray) -> np.ndarray:
    T, H, W, C = frames.shape
    
    cum_flow = np.zeros((H, W, 2), dtype=np.float32)
    aligned_frames = [frames[0].copy()]
    
    for i in range(len(flows)):
        cum_flow += flows[i]
        
        flow_map = np.zeros((H, W, 2), dtype=np.float32)
        flow_map[:, :, 0] = np.arange(W)[np.newaxis, :] - cum_flow[:, :, 0]
        flow_map[:, :, 1] = np.arange(H)[:, np.newaxis] - cum_flow[:, :, 1]
        
        aligned = cv2.remap(
            frames[i + 1],
            flow_map[:, :, 0].astype(np.float32),
            flow_map[:, :, 1].astype(np.float32),
            cv2.INTER_LINEAR
        )
        aligned_frames.append(aligned)
    
    aligned_stack = np.stack(aligned_frames)
    temporal_median = np.median(aligned_stack, axis=0).astype(np.uint8)
    mask_3c = np.stack([mask] * 3, axis=-1)
    fg_color = np.full_like(temporal_median, 255)
    bg_color = np.full_like(temporal_median, 0)
    decoded = np.where(mask_3c == 1, fg_color, bg_color).astype(np.uint8)
    
    return decoded


def visualize_flow(flow: np.ndarray) -> np.ndarray:
    """convert optical flow field to HSV color visualization."""
    h, w, _ = flow.shape
    mag, ang = cv2.cartToPolar(flow[:, :, 0], flow[:, :, 1])
    hsv = np.zeros((h, w, 3), dtype=np.uint8)
    hsv[:, :, 0] = ang * 180 / np.pi / 2
    hsv[:, :, 1] = 255
    hsv[:, :, 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return rgb


def save_tdp_visualization(video_path: str, frames: np.ndarray, flows: np.ndarray,
                           mask: np.ndarray, decoded: np.ndarray, output_dir: str):
    """save side-by-side visualization: raw | flow | mask | decoded."""
    os.makedirs(output_dir, exist_ok=True)
    video_name = Path(video_path).stem
    mid = len(frames) // 2
    raw_frame = frames[mid]
    
    if len(flows) > 0:
        avg_flow = np.mean(flows, axis=0)
        flow_vis = visualize_flow(avg_flow)
    else:
        flow_vis = np.zeros_like(raw_frame)
    
    mask_vis = (mask * 255).astype(np.uint8)
    mask_vis = cv2.cvtColor(mask_vis, cv2.COLOR_GRAY2BGR)
    
    vis = np.concatenate([raw_frame, flow_vis, mask_vis, decoded], axis=1)
    
    output_path = os.path.join(output_dir, f"{video_name}_tdp.png")
    cv2.imwrite(output_path, vis)
    return output_path


def run_tdp_pipeline(
    video_path: str,
    flow_method: str = "farneback",
    clustering_method: str = "kmeans",
    decode_method: str = "binary",
    decode_style: str = "binary",
    category: str = "words",
    k: int = 2,
    max_frames: int = 32,
    target_size: tuple = (640, 640),
    device: str = "cpu",
    output_dir: str = None
) -> dict:
    frames = load_video_frames(video_path, max_frames=max_frames, target_size=target_size)
    
    if flow_method == "raft":
        flows = compute_optical_flow_raft(frames, device=device)
    elif flow_method == "farneback":
        num_pairs = len(frames) - 1 if category == "words" else 8
        flows = compute_optical_flow_farneback(frames, num_pairs=num_pairs)
    elif flow_method == "frame_diff":
        diffs = compute_frame_differencing(frames)
        flows = None
    else:
        raise ValueError(f"Unknown flow method: {flow_method}")
    
    if clustering_method == "kmeans" and flows is not None:
        mask = cluster_motion_vectors(flows, k=k)
    elif clustering_method == "direction" and flows is not None:
        mask = cluster_by_flow_direction(flows)
    elif clustering_method == "diff_cluster" or flows is None:
        if flows is None:
            diffs = compute_frame_differencing(frames)
        mask = cluster_frame_differences(diffs, k=k)
    else:
        raise ValueError(f"Unknown clustering method: {clustering_method}")
    
    if decode_method == "aligned" and flows is not None:
        decoded_frame = decode_with_temporal_alignment(frames, flows, mask)
    else:
        decoded_frame = decode_temporal_content(frames, mask, method="median",
                                                category=category, decode_style=decode_style)
    
    flow_stats = {}
    if flows is not None:
        avg_flow = np.mean(flows, axis=0)
        magnitudes = np.linalg.norm(avg_flow, axis=-1)
        flow_stats = {
            "mean_magnitude": float(np.mean(magnitudes)),
            "max_magnitude": float(np.max(magnitudes)),
            "std_magnitude": float(np.std(magnitudes)),
            "fg_ratio": float(np.mean(mask == 1)),
        }
    
    result = {
        "video_path": video_path,
        "decoded_frame": decoded_frame,
        "mask": mask,
        "flow_stats": flow_stats,
        "num_frames": len(frames),
    }
    
    if output_dir:
        if flows is not None:
            vis_path = save_tdp_visualization(
                video_path, frames, flows, mask, decoded_frame, output_dir
            )
            result["visualization_path"] = vis_path
        
        decoded_path = os.path.join(output_dir, f"{Path(video_path).stem}_decoded.png")
        cv2.imwrite(decoded_path, decoded_frame)
        result["decoded_path"] = decoded_path
    
    return result


def process_spookybench(
    data_dir: str,
    output_dir: str,
    categories: list = None,
    flow_method: str = "farneback",
    clustering_method: str = "kmeans",
    decode_style: str = "binary",
    k: int = 2,
    max_frames: int = 32,
    target_size: tuple = (640, 640),
    device: str = "cpu",
    max_videos: int = None
) -> list:
    """Batch-process all SpookyBench videos through TDP."""
    dataset_dir = os.path.join(data_dir, "SpookyBenchDatasets")
    all_categories = ["words", "shapes", "objects", "videos"]
    
    if categories is None:
        categories = all_categories
    
    os.makedirs(output_dir, exist_ok=True)
    results = []
    
    for category in categories:
        cat_dir = os.path.join(dataset_dir, category)
        if not os.path.exists(cat_dir):
            print(f"Warning: category directory not found: {cat_dir}")
            continue
        
        cat_output = os.path.join(output_dir, category)
        os.makedirs(cat_output, exist_ok=True)
        
        video_files = sorted([
            f for f in os.listdir(cat_dir) 
            if f.endswith(('.mp4', '.avi', '.webm', '.mov'))
        ])
        
        if max_videos:
            video_files = video_files[:max_videos]
        
        print(f"\nProcessing category: {category} ({len(video_files)} videos)")
        
        for vf in tqdm(video_files, desc=f"  {category}"):
            video_path = os.path.join(cat_dir, vf)
            try:
                result = run_tdp_pipeline(
                    video_path=video_path,
                    flow_method=flow_method,
                    clustering_method=clustering_method,
                    decode_style=decode_style,
                    category=category,
                    k=k,
                    max_frames=max_frames,
                    target_size=target_size,
                    device=device,
                    output_dir=cat_output
                )
                result["category"] = category
                result["video_name"] = vf
                result.pop("decoded_frame", None)
                result.pop("mask", None)
                results.append(result)
            except Exception as e:
                print(f"  Error processing {vf}: {e}")
                results.append({
                    "video_path": video_path,
                    "category": category,
                    "video_name": vf,
                    "error": str(e)
                })
    
    summary_path = os.path.join(output_dir, "tdp_results.json")
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to: {summary_path}")
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Temporal Decoding Preprocessor (TDP) for SpookyBench"
    )
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Path to spooky_bench dataset directory")
    parser.add_argument("--output_dir", type=str, default="./tdp_output",
                        help="Output directory for decoded frames")
    parser.add_argument("--categories", nargs="+", default=None,
                        choices=["words", "shapes", "objects", "videos"],
                        help="Categories to process (default: all)")
    parser.add_argument("--flow_method", type=str, default="farneback",
                        choices=["raft", "farneback", "frame_diff"],
                        help="Optical flow method")
    parser.add_argument("--clustering", type=str, default="kmeans",
                        choices=["kmeans", "direction", "diff_cluster"],
                        help="Motion clustering method")
    parser.add_argument("--k", type=int, default=2,
                        help="Number of clusters for k-means")
    parser.add_argument("--max_frames", type=int, default=32,
                        help="Maximum frames to sample per video")
    parser.add_argument("--device", type=str, default="cpu",
                        help="Device for RAFT (cpu, cuda)")
    parser.add_argument("--max_videos", type=int, default=None,
                        help="Max videos per category (for testing)")
    parser.add_argument("--single_video", type=str, default=None,
                        help="Process a single video (for quick testing)")
    
    args = parser.parse_args()
    
    if args.single_video:
        print(f"Processing single video: {args.single_video}")
        result = run_tdp_pipeline(
            video_path=args.single_video,
            flow_method=args.flow_method,
            clustering_method=args.clustering,
            k=args.k,
            max_frames=args.max_frames,
            device=args.device,
            output_dir=args.output_dir
        )
        print(f"Flow stats: {result.get('flow_stats', {})}")
        print(f"Decoded frame saved to: {result.get('decoded_path', 'N/A')}")
    else:
        results = process_spookybench(
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            categories=args.categories,
            flow_method=args.flow_method,
            clustering_method=args.clustering,
            k=args.k,
            max_frames=args.max_frames,
            device=args.device,
            max_videos=args.max_videos
        )
        
        total = len(results)
        errors = sum(1 for r in results if "error" in r)
        print(f"\nSummary: {total - errors}/{total} videos processed successfully")


if __name__ == "__main__":
    main()
