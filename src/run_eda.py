"""Exploratory Data Analysis (EDA) script for tabular and image datasets.

Generates summary statistics and Matplotlib visualizations under results/plots/
covering all required EDA checks:
- Dataset shape, missing values, duplicate records, statistical summary
- Damage category distribution
- Product price distribution
- Financial loss distribution
- Correlation analysis
- Sample package images from each damage category
"""

import json
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.preprocessing import CLASS_FOLDERS, FOLDER_TO_DISPLAY, VALID_IMAGE_EXTENSIONS


def run_tabular_eda(
    csv_path: str = "data/financial_loss.csv",
    plots_dir: str = "results/plots",
    summary_output_path: str = "results/eda_summary.json",
) -> dict:
    """Compute tabular EDA statistics and save distribution and correlation plots."""
    df = pd.read_csv(csv_path)
    os.makedirs(plots_dir, exist_ok=True)

    missing_values = {col: int(cnt) for col, cnt in df.isna().sum().items()}
    duplicate_count = int(df.duplicated().sum())
    stats_summary = df.describe(include="all").fillna("").to_dict()

    # 1. Damage Category Distribution
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    counts = df["damage_severity"].value_counts().reindex(
        ["No Damage", "Minor Damage", "Severe Damage"], fill_value=0
    )
    colors = ["#2A9D8F", "#E9C46A", "#E76F51"]
    ax.bar(counts.index, counts.values, color=colors, width=0.55)
    ax.set_title("Damage Category Distribution (Tabular Dataset)")
    ax.set_xlabel("Damage Severity")
    ax.set_ylabel("Number of Records")
    for i, val in enumerate(counts.values):
        ax.text(i, val, str(val), ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "eda_damage_distribution.png"), dpi=150)
    plt.close(fig)

    # 2. Product Price & Financial Loss Distributions
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].hist(df["product_price"].dropna(), bins=35, color="#2E86AB", edgecolor="white")
    axes[0].set_title("Product Price Distribution (INR)")
    axes[0].set_xlabel("Product Price (INR)")
    axes[0].set_ylabel("Frequency")

    axes[1].hist(df["financial_loss"].dropna(), bins=35, color="#E76F51", edgecolor="white")
    axes[1].set_title("Financial Loss Distribution (INR)")
    axes[1].set_xlabel("Financial Loss (INR)")
    axes[1].set_ylabel("Frequency")

    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "eda_price_and_loss_distributions.png"), dpi=150)
    plt.close(fig)

    # 3. Correlation Analysis (numeric features + ordinal severity)
    df_corr = df.copy()
    severity_map = {"No Damage": 0, "Minor Damage": 1, "Severe Damage": 2}
    df_corr["damage_severity_code"] = df_corr["damage_severity"].map(severity_map)
    numeric_cols = [
        "product_price",
        "package_weight",
        "transportation_distance",
        "damage_severity_code",
        "financial_loss",
    ]
    corr_matrix = df_corr[numeric_cols].corr()

    fig, ax = plt.subplots(figsize=(7, 5.5))
    im = ax.imshow(corr_matrix.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.figure.colorbar(im, ax=ax)
    labels = [
        "Price",
        "Weight",
        "Distance",
        "Severity Code",
        "Financial Loss",
    ]
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_yticklabels(labels)
    ax.set_title("Correlation Matrix (Numeric & Ordinal Features)")

    for i in range(len(labels)):
        for j in range(len(labels)):
            val = corr_matrix.values[i, j]
            ax.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                color="white" if abs(val) > 0.55 else "black",
                fontsize=9,
            )
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "eda_correlation_matrix.png"), dpi=150)
    plt.close(fig)

    summary = {
        "tabular_shape": [int(df.shape[0]), int(df.shape[1])],
        "missing_values": missing_values,
        "duplicate_records": duplicate_count,
        "damage_severity_counts": {k: int(v) for k, v in counts.items()},
        "correlation_with_financial_loss": {
            k: round(float(v), 4)
            for k, v in corr_matrix["financial_loss"].items()
        },
        "numeric_describe": {
            col: {
                stat: round(float(val), 2) if isinstance(val, (int, float, np.number)) else str(val)
                for stat, val in col_stats.items()
            }
            for col, col_stats in df.describe().to_dict().items()
        },
    }

    os.makedirs(os.path.dirname(summary_output_path), exist_ok=True)
    with open(summary_output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Tabular EDA complete. Shape: {df.shape}, Duplicates: {duplicate_count}")
    return summary


def run_image_eda(
    image_dir: str = "data/images",
    plots_dir: str = "results/plots",
    summary_output_path: str = "results/eda_summary.json",
) -> dict:
    """Count images per class, plot class distribution, and plot sample images."""
    os.makedirs(plots_dir, exist_ok=True)
    class_counts = {}
    sample_paths = {}

    for folder in CLASS_FOLDERS:
        folder_path = os.path.join(image_dir, folder)
        if not os.path.isdir(folder_path):
            continue
        files = sorted(
            f
            for f in os.listdir(folder_path)
            if f.lower().endswith(VALID_IMAGE_EXTENSIONS)
        )
        display_name = FOLDER_TO_DISPLAY[folder]
        class_counts[display_name] = len(files)
        sample_paths[display_name] = [os.path.join(folder_path, f) for f in files[:3]]

    if not class_counts:
        print("No image folders found for image EDA.")
        return {}

    # Image class distribution plot
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    names = list(class_counts.keys())
    vals = list(class_counts.values())
    colors = ["#2A9D8F", "#E9C46A", "#E76F51"]
    ax.bar(names, vals, color=colors[: len(names)], width=0.55)
    ax.set_title("Package Image Dataset Distribution")
    ax.set_xlabel("Damage Category")
    ax.set_ylabel("Image Count")
    for i, v in enumerate(vals):
        ax.text(i, v, str(v), ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "eda_image_class_distribution.png"), dpi=150)
    plt.close(fig)

    # Sample package images grid (3 classes x 3 samples)
    fig, axes = plt.subplots(len(CLASS_FOLDERS), 3, figsize=(10, 9))
    for row_idx, folder in enumerate(CLASS_FOLDERS):
        display_name = FOLDER_TO_DISPLAY[folder]
        paths = sample_paths.get(display_name, [])
        for col_idx in range(3):
            ax = axes[row_idx, col_idx]
            ax.axis("off")
            if col_idx < len(paths):
                bgr = cv2.imread(paths[col_idx])
                if bgr is not None:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    ax.imshow(rgb)
                    ax.set_title(f"{display_name} #{col_idx + 1}", fontsize=10)
    plt.suptitle("Sample Package Images by Damage Category", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "eda_sample_images.png"), dpi=150)
    plt.close(fig)

    # Merge image counts into eda_summary.json if it exists
    summary = {}
    if os.path.exists(summary_output_path):
        with open(summary_output_path, "r", encoding="utf-8") as f:
            summary = json.load(f)
    summary["image_class_counts"] = class_counts
    summary["total_images"] = int(sum(class_counts.values()))
    with open(summary_output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Image EDA complete. Class counts:", class_counts)
    return summary


if __name__ == "__main__":
    run_tabular_eda()
    run_image_eda()
