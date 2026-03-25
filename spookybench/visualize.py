"""generate figures and tables for paper results."""

import os
import json
import argparse
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path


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


def create_tdp_pipeline_figure(tdp_output_dir: str, output_path: str,
                                num_examples: int = 3):
    set_style()
    
    vis_files = []
    for root, dirs, files in os.walk(tdp_output_dir):
        for f in files:
            if f.endswith("_tdp.png"):
                vis_files.append(os.path.join(root, f))
    
    vis_files = sorted(vis_files)[:num_examples]
    
    if not vis_files:
        print("no TDP visualizations found. Run tdp_pipeline.py first.")
        return
    
    fig, axes = plt.subplots(len(vis_files), 4, figsize=(12, 3 * len(vis_files)))
    if len(vis_files) == 1:
        axes = axes.reshape(1, -1)
    
    column_titles = ["Raw Frame", "Optical Flow", "Motion Mask", "Decoded Frame"]
    
    for i, vf in enumerate(vis_files):
        vis = cv2.imread(vf)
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
                axes[i, j].set_title(column_titles[j], fontweight='bold')
        
        video_name = Path(vf).stem.replace("_tdp", "")
        category = Path(vf).parent.name
        axes[i, 0].set_ylabel(f"{category}\n{video_name}", rotation=0, labelpad=80,
                               fontsize=8, ha='right', va='center')
    
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"pipeline figure saved to: {output_path}")


def generate_latex_results_table(results_json: str, output_path: str):
    with open(results_json) as f:
        data = json.load(f)
    
    summaries = data.get("summaries", {})
    
    categories = set()
    for method_data in summaries.values():
        categories.update(k for k in method_data.keys() if k != "overall")
    categories = sorted(categories)
    
    lines = []
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append("\\caption{SpookyBench accuracy (\\%) by method and category.}")
    lines.append("\\label{tab:main_results}")
    
    col_spec = "l" + "c" * (len(categories) + 1)
    lines.append(f"\\begin{{tabular}}{{{col_spec}}}")
    lines.append("\\toprule")
    
    header = "Method & " + " & ".join(cat.capitalize() for cat in categories) + " & Overall \\\\"
    lines.append(header)
    lines.append("\\midrule")
    
    for method_name, method_data in summaries.items():
        row = [method_name]
        for cat in categories:
            if cat in method_data:
                acc = method_data[cat]["accuracy"] * 100
                row.append(f"{acc:.1f}")
            else:
                row.append("--")
        
        if "overall" in method_data:
            acc = method_data["overall"]["accuracy"] * 100
            row.append(f"{acc:.1f}")
        else:
            row.append("--")
        
        lines.append(" & ".join(row) + " \\\\")
    
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")
    
    latex_str = "\n".join(lines)
    
    with open(output_path, "w") as f:
        f.write(latex_str)
    
    print(f"LaTeX table saved to: {output_path}")
    return latex_str


def create_tds_chart(tds_results: dict, output_path: str):
    set_style()
    
    corruptions = list(tds_results.keys())
    categories = set()
    for corr_data in tds_results.values():
        categories.update(k for k in corr_data.keys() 
                         if k not in ["corruption_type", "overall"])
    categories = sorted(categories)
    
    x = np.arange(len(corruptions))
    width = 0.8 / max(len(categories), 1)
    
    fig, ax = plt.subplots(figsize=(8, 4))
    
    for i, cat in enumerate(categories):
        tds_values = []
        for corr in corruptions:
            tds_val = tds_results[corr].get(cat, {}).get("tds", 0)
            tds_values.append(tds_val)
        
        ax.bar(x + i * width, tds_values, width, label=cat.capitalize())
    
    ax.set_xlabel("Corruption Type")
    ax.set_ylabel("Temporal Dependency Score (TDS)")
    ax.set_title("Temporal Dependency Analysis")
    ax.set_xticks(x + width * (len(categories) - 1) / 2)
    ax.set_xticklabels([c.replace("_", "\n") for c in corruptions], rotation=0)
    ax.legend()
    ax.set_ylim(0, 1.1)
    ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"TDS chart saved to: {output_path}")


def create_ablation_plots(ablation_json: str, output_dir: str):
    set_style()
    os.makedirs(output_dir, exist_ok=True)
    
    with open(ablation_json) as f:
        data = json.load(f)
    
    for ablation_name, configs in data.items():
        fig, ax = plt.subplots(figsize=(6, 4))
        
        config_names = []
        magnitudes = []
        
        for config in configs:
            if "error" in config:
                continue
            config_names.append(config["config_name"].split("=")[-1])
            magnitudes.append(config.get("avg_flow_magnitude", 0))
        
        ax.bar(range(len(config_names)), magnitudes)
        ax.set_xticks(range(len(config_names)))
        ax.set_xticklabels(config_names, rotation=45, ha='right')
        ax.set_ylabel("Avg Flow Magnitude")
        ax.set_title(f"Ablation: {ablation_name.replace('_', ' ').title()}")
        
        plt.tight_layout()
        out = os.path.join(output_dir, f"ablation_{ablation_name}.pdf")
        plt.savefig(out)
        plt.close()
        print(f"Ablation plot saved to: {out}")


def create_comparison_chart(results_json: str, output_path: str):
    set_style()
    
    with open(results_json) as f:
        data = json.load(f)
    
    summaries = data.get("summaries", {})
    
    methods = list(summaries.keys())
    categories = set()
    for md in summaries.values():
        categories.update(k for k in md.keys() if k != "overall")
    categories = sorted(categories)
    
    x = np.arange(len(methods))
    width = 0.8 / max(len(categories) + 1, 1)
    
    fig, ax = plt.subplots(figsize=(10, 5))
    
    for i, cat in enumerate(categories):
        accs = [summaries[m].get(cat, {}).get("accuracy", 0) * 100 for m in methods]
        ax.bar(x + i * width, accs, width, label=cat.capitalize())
    
    overall_accs = [summaries[m].get("overall", {}).get("accuracy", 0) * 100 for m in methods]
    ax.bar(x + len(categories) * width, overall_accs, width, 
           label="Overall", color='darkgray', edgecolor='black')
    
    ax.set_xlabel("Method")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("SpookyBench Performance Comparison")
    ax.set_xticks(x + width * len(categories) / 2)
    ax.set_xticklabels(methods, rotation=30, ha='right')
    ax.legend()
    ax.set_ylim(0, 105)
    
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Comparison chart saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate paper figures")
    parser.add_argument("--tdp_output", type=str, default="./tdp_output",
                        help="TDP output directory (for pipeline figure)")
    parser.add_argument("--results_json", type=str, default=None,
                        help="Evaluation results JSON (for tables/charts)")
    parser.add_argument("--ablation_json", type=str, default=None,
                        help="Ablation results JSON")
    parser.add_argument("--output_dir", type=str, default="./figures",
                        help="Output directory for figures")
    
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    
    create_tdp_pipeline_figure(
        args.tdp_output,
        os.path.join(args.output_dir, "tdp_pipeline.pdf")
    )
    
    if args.results_json and os.path.exists(args.results_json):
        generate_latex_results_table(
            args.results_json,
            os.path.join(args.output_dir, "results_table.tex")
        )
        create_comparison_chart(
            args.results_json,
            os.path.join(args.output_dir, "comparison_chart.pdf")
        )
    
    if args.ablation_json and os.path.exists(args.ablation_json):
        create_ablation_plots(args.ablation_json, args.output_dir)


if __name__ == "__main__":
    main()
