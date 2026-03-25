"""Generate all figures and tables for the paper."""
import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ABLATION_JSON = os.path.join(PROJECT_DIR, "outputs/ablations_7b/ablation_results_20260324_125449.json")
TDP_OUTPUT = os.path.join(PROJECT_DIR, "tdp_output_v10")

MODELS = {
    "Qwen2.5-VL-7B": {
        "results": os.path.join(PROJECT_DIR, "outputs/qwen_7b/results_20260324_095626.json"),
        "tds": {
            "reverse": os.path.join(PROJECT_DIR, "outputs/qwen_7b/tds_reverse/results_20260324_130451.json"),
            "shuffle": os.path.join(PROJECT_DIR, "outputs/qwen_7b/tds_shuffle/results_20260324_131137.json"),
            "fps_4x": os.path.join(PROJECT_DIR, "outputs/qwen_7b/tds_fps_4x/results_20260324_131804.json"),
            "freeze": os.path.join(PROJECT_DIR, "outputs/qwen_7b/tds_freeze/results_20260324_132547.json"),
        },
        "has_b3": True,
    },
    "Qwen2.5-VL-3B": {
        "results": os.path.join(PROJECT_DIR, "outputs/qwen_3b/results_20260324_173902.json"),
        "tds": {
            "reverse": os.path.join(PROJECT_DIR, "outputs/qwen_3b/tds_reverse/results_20260324_174609.json"),
            "shuffle": os.path.join(PROJECT_DIR, "outputs/qwen_3b/tds_shuffle/results_20260324_175330.json"),
            "fps_4x": os.path.join(PROJECT_DIR, "outputs/qwen_3b/tds_fps_4x/results_20260324_180049.json"),
            "freeze": os.path.join(PROJECT_DIR, "outputs/qwen_3b/tds_freeze/results_20260324_180702.json"),
        },
        "has_b3": True,
    },
    "LLaVA-NeXT-7B": {
        "results": os.path.join(PROJECT_DIR, "outputs/llava/results_20260325_123655.json"),
        "tds": {
            "reverse": os.path.join(PROJECT_DIR, "outputs/llava/tds_reverse/results_20260325_124315.json"),
            "shuffle": os.path.join(PROJECT_DIR, "outputs/llava/tds_shuffle/results_20260325_124945.json"),
            "fps_4x": os.path.join(PROJECT_DIR, "outputs/llava/tds_fps_4x/results_20260325_125612.json"),
            "freeze": os.path.join(PROJECT_DIR, "outputs/llava/tds_freeze/results_20260325_130309.json"),
        },
        "has_b3": False,
    },
}

RESULTS_JSON = MODELS["Qwen2.5-VL-7B"]["results"]
TDS_FILES = MODELS["Qwen2.5-VL-7B"]["tds"]

OUTPUT_DIR = os.path.join(PROJECT_DIR, "paper/figures_v10")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def set_style():
    plt.rcParams.update({
        'font.size': 10,
        'font.family': 'serif',
        'axes.labelsize': 11,
        'axes.titlesize': 12,
        'legend.fontsize': 9,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.05,
    })
    sns.set_palette("colorblind")


def create_comparison_chart():
    set_style()

    model_names = list(MODELS.keys())
    methods_common = ["B1: Single Frame", "B2: Mean Pool", "B2: Median Pool", "P1: TDP + VLM"]
    categories = ["words", "shapes", "objects", "videos", "overall"]
    cat_labels = [c.capitalize() for c in categories]

    fig, axes = plt.subplots(1, len(model_names), figsize=(5 * len(model_names), 5), sharey=True)
    colors = sns.color_palette("colorblind", len(categories))

    for ax_idx, model_name in enumerate(model_names):
        ax = axes[ax_idx]
        with open(MODELS[model_name]["results"]) as f:
            data = json.load(f)
        summaries = data["summaries"]

        methods = [m for m in methods_common if m in summaries]
        if MODELS[model_name]["has_b3"] and "B3: Native Video" in summaries:
            methods.insert(3, "B3: Native Video")

        x = np.arange(len(methods))
        width = 0.15

        for i, cat in enumerate(categories):
            accs = [summaries[m].get(cat, {}).get("accuracy", 0) * 100 for m in methods]
            ax.bar(x + i * width, accs, width, label=cat_labels[i] if ax_idx == 0 else "",
                   color=colors[i])

        ax.set_xlabel("Method")
        if ax_idx == 0:
            ax.set_ylabel("Accuracy (%)")
        ax.set_title(model_name)
        ax.set_xticks(x + width * (len(categories) - 1) / 2)
        ax.set_xticklabels([m.split(":")[0] for m in methods], rotation=0, ha='center', fontsize=8)
        ax.set_ylim(0, 100)
        ax.grid(axis='y', alpha=0.3)

    axes[0].legend(loc='upper left', ncol=2, fontsize=8)
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "comparison_chart.pdf")
    plt.savefig(out)
    plt.close()
    print(f"Saved: {out}")


def create_tds_chart():
    set_style()

    corruptions = ["reverse", "shuffle", "fps_4x", "freeze"]
    corruption_labels = ["Reverse", "Shuffle", "4× Sub.", "Freeze"]
    model_names = list(MODELS.keys())

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    colors = sns.color_palette("colorblind", len(model_names))

    # left panel: P1 overall accuracy under each corruption, grouped by model
    ax = axes[0]
    x = np.arange(len(corruptions))
    width = 0.25
    for mi, model_name in enumerate(model_names):
        accs = []
        for corr in corruptions:
            with open(MODELS[model_name]["tds"][corr]) as f:
                tds_data = json.load(f)
            acc = tds_data["summaries"].get("P1: TDP + VLM", {}).get("overall", {}).get("accuracy", 0) * 100
            accs.append(acc)
        ax.bar(x + mi * width, accs, width, label=model_name, color=colors[mi])
    ax.set_xlabel("Corruption Type")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("P1 (TDP) overall accuracy under corruption")
    ax.set_xticks(x + width * (len(model_names) - 1) / 2)
    ax.set_xticklabels(corruption_labels)
    ax.legend(fontsize=8)
    ax.set_ylim(0, 70)
    ax.grid(axis='y', alpha=0.3)

    # right panel: TDS overall per model
    ax2 = axes[1]
    all_tds = {}
    for mi, model_name in enumerate(model_names):
        with open(MODELS[model_name]["results"]) as f:
            orig = json.load(f)
        orig_acc = orig["summaries"]["P1: TDP + VLM"].get("overall", {}).get("accuracy", 0)
        tds_vals = []
        for corr in corruptions:
            with open(MODELS[model_name]["tds"][corr]) as f:
                tds_data = json.load(f)
            corr_acc = tds_data["summaries"].get("P1: TDP + VLM", {}).get("overall", {}).get("accuracy", 0)
            tds = max(0, 1 - corr_acc / orig_acc) if orig_acc > 0 else 0
            tds_vals.append(tds)
        all_tds[model_name] = tds_vals
        ax2.bar(x + mi * width, tds_vals, width, label=model_name, color=colors[mi])

    ax2.set_xlabel("Corruption Type")
    ax2.set_ylabel("Temporal Dependency Score")
    ax2.set_title("TDS of P1 (TDP) across models")
    ax2.set_xticks(x + width * (len(model_names) - 1) / 2)
    ax2.set_xticklabels(corruption_labels)
    ax2.legend(fontsize=8)
    ax2.set_ylim(0, 1.15)
    ax2.axhline(y=1.0, color='gray', linestyle='--', alpha=0.3)
    ax2.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "tds_analysis.pdf")
    plt.savefig(out)
    plt.close()
    print(f"Saved: {out}")

    return all_tds


def create_ablation_plots():
    set_style()
    
    with open(ABLATION_JSON) as f:
        data = json.load(f)
    
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    
    ablation_titles = {
        "flow_method": "Flow Estimation Method",
        "num_clusters": "Number of Clusters (k)",
        "num_frames": "Number of Input Frames",
        "clustering_method": "Clustering Method",
    }
    
    ablation_xlabels = {
        "flow_method": ["Farneback", "RAFT", "Frame Diff"],
        "num_clusters": ["k=2", "k=3", "k=4"],
        "num_frames": ["T=8", "T=16", "T=32", "T=64"],
        "clustering_method": ["K-Means", "Direction"],
    }
    
    for idx, (abl_name, configs) in enumerate(data.items()):
        ax = axes[idx // 2][idx % 2]
        
        magnitudes = []
        labels = ablation_xlabels.get(abl_name, [])
        
        for i, config in enumerate(configs):
            if "error" in config:
                magnitudes.append(0)
            else:
                magnitudes.append(config.get("avg_flow_magnitude", 0))
        
        colors_abl = sns.color_palette("colorblind", len(magnitudes))
        bars = ax.bar(range(len(magnitudes)), magnitudes, color=colors_abl)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels)
        ax.set_ylabel("Avg Flow Magnitude")
        ax.set_title(ablation_titles.get(abl_name, abl_name))
        ax.grid(axis='y', alpha=0.3)
        
        for bar, val in zip(bars, magnitudes):
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                    f'{val:.2f}', ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "ablation_studies.pdf")
    plt.savefig(out)
    plt.close()
    print(f"Saved: {out}")


def create_pipeline_figure():
    import cv2
    set_style()
    
    SELECTED_EXAMPLES = [
        {
            "tdp": f"{TDP_OUTPUT}/words/04f886cbeb6e_tdp.png",
            "cat": "Words",
            "gt": "nebulae glow bright",
            "pred": "nebulae glow bright",
        },
        {
            "tdp": f"{TDP_OUTPUT}/shapes/e4a95179f9a1_tdp.png",
            "cat": "Shapes",
            "gt": "star",
            "pred": "star",
        },
        {
            "tdp": f"{TDP_OUTPUT}/images/0007182ab360_tdp.png",
            "cat": "Objects",
            "gt": "elephant",
            "pred": "elephant",
        },
        {
            "tdp": f"{TDP_OUTPUT}/videos/4e28a735ca87_tdp.png",
            "cat": "Videos",
            "gt": "person walking",
            "pred": "Person walking",
        },
    ]
    
    examples = [e for e in SELECTED_EXAMPLES if os.path.exists(e["tdp"])]
    if not examples:
        print("No TDP visualizations found — skipping pipeline figure")
        return
    
    fig, axes = plt.subplots(len(examples), 4, figsize=(12, 3 * len(examples)))
    if len(examples) == 1:
        axes = axes.reshape(1, -1)
    
    column_titles = ["Raw Frame", "Optical Flow", "Motion Mask", "Decoded Frame"]
    
    for i, ex in enumerate(examples):
        vis = cv2.imread(ex["tdp"])
        if vis is None:
            continue
        vis = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        h, w, _ = vis.shape
        panel_w = w // 4
        
        for j in range(4):
            panel = vis[:, j * panel_w:(j + 1) * panel_w]
            axes[i, j].imshow(panel)
            axes[i, j].axis('off')
            if i == 0:
                axes[i, j].set_title(column_titles[j], fontweight='bold', fontsize=11)
        
        axes[i, 0].set_ylabel(ex["cat"], rotation=0, labelpad=55,
                               fontsize=10, ha='right', va='center', fontweight='bold')
        
        axes[i, 3].text(0.5, -0.08, f'GT: "{ex["gt"]}"  |  Pred: "{ex["pred"]}"',
                        transform=axes[i, 3].transAxes, fontsize=7.5,
                        ha='center', va='top', style='italic',
                        color='darkgreen')
    
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "tdp_pipeline.pdf")
    plt.savefig(out)
    plt.close()
    print(f"Saved: {out}")


def generate_latex_tables():
    categories = ["words", "shapes", "objects", "videos"]

    # table 1: multi-model main results
    lines = []
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append("\\caption{SpookyBench accuracy (\\%) by method and category across three VLMs.}")
    lines.append("\\label{tab:main_results}")
    lines.append("\\begin{tabular}{llccccc}")
    lines.append("\\toprule")
    lines.append("Model & Method & Words & Shapes & Objects & Videos & Overall \\\\")

    for model_name, mcfg in MODELS.items():
        lines.append("\\midrule")
        lines.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{model_name}}}}} \\\\")
        with open(mcfg["results"]) as f:
            data = json.load(f)
        summaries = data["summaries"]
        b3_placeholder = None if mcfg["has_b3"] else \
            "& B3: Native Video & \\multicolumn{5}{c}{N/A (image-only)} \\\\"
        for method_name, method_data in summaries.items():
            if b3_placeholder and "P1" in method_name:
                lines.append(b3_placeholder)
            overall = method_data.get("overall", {})
            is_p1 = "P1" in method_name
            cells = []
            for cat in categories:
                acc = method_data.get(cat, {}).get("accuracy", 0) * 100
                val = f"{acc:.1f}"
                cells.append(f"\\textbf{{{val}}}" if is_p1 else val)
            ov = f"{overall.get('accuracy', 0) * 100:.1f}"
            cells.append(f"\\textbf{{{ov}}}" if is_p1 else ov)
            name = f"\\textbf{{{method_name}}}" if is_p1 else method_name
            lines.append(f"& {name} & {' & '.join(cells)} \\\\")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")

    table1 = "\n".join(lines)
    out1 = os.path.join(OUTPUT_DIR, "results_table.tex")
    with open(out1, "w") as f:
        f.write(table1)
    print(f"Saved: {out1}")

    # table 2: multi-model TDS
    corruptions = ["reverse", "shuffle", "fps_4x", "freeze"]
    lines2 = []
    lines2.append("\\begin{table}[t]")
    lines2.append("\\centering")
    lines2.append("\\caption{Temporal Dependency Score (TDS) of P1 (TDP) under corruption across models.}")
    lines2.append("\\label{tab:tds}")
    lines2.append("\\begin{tabular}{llcccc}")
    lines2.append("\\toprule")
    lines2.append("Model & Method & Reverse & Shuffle & 4$\\times$ Sub. & Freeze \\\\")

    for model_name, mcfg in MODELS.items():
        lines2.append("\\midrule")
        lines2.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{model_name}}}}} \\\\")
        with open(mcfg["results"]) as f:
            orig = json.load(f)
        orig_sum = orig["summaries"]

        tds_methods = []
        if mcfg["has_b3"] and "B3: Native Video" in orig_sum:
            tds_methods.append("B3: Native Video")
        tds_methods.append("P1: TDP + VLM")

        for method in tds_methods:
            is_p1 = "P1" in method
            orig_acc = orig_sum.get(method, {}).get("overall", {}).get("accuracy", 0)
            cells = []
            for corr in corruptions:
                with open(mcfg["tds"][corr]) as f:
                    tds_data = json.load(f)
                corr_acc = tds_data["summaries"].get(method, {}).get("overall", {}).get("accuracy", 0)
                tds = max(0, 1 - corr_acc / orig_acc) if orig_acc > 0 else 0
                val = f"{tds:.2f}"
                cells.append(f"\\textbf{{{val}}}" if is_p1 else val)
            name = f"\\textbf{{{method}}}" if is_p1 else method
            lines2.append(f"& {name} & {' & '.join(cells)} \\\\")

    lines2.append("\\bottomrule")
    lines2.append("\\end{tabular}")
    lines2.append("\\end{table}")

    table2 = "\n".join(lines2)
    out2 = os.path.join(OUTPUT_DIR, "tds_table.tex")
    with open(out2, "w") as f:
        f.write(table2)
    print(f"Saved: {out2}")

    return table1, table2


if __name__ == "__main__":
    print(f"Output directory: {OUTPUT_DIR}\n")
    
    print("=== 1. Comparison Chart ===")
    create_comparison_chart()
    
    print("\n=== 2. TDS Analysis ===")
    tds_scores = create_tds_chart()
    
    print("\n=== 3. Ablation Plots ===")
    create_ablation_plots()
    
    print("\n=== 4. Pipeline Figure ===")
    create_pipeline_figure()
    
    print("\n=== 5. LaTeX Tables ===")
    generate_latex_tables()
    
    print(f"\nAll figures saved to: {OUTPUT_DIR}")
