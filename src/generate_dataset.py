"""Synthetic tabular dataset generator for warehouse package financial loss.

NOTE: This module generates a realistic *synthetic* dataset for demonstration
and educational purposes. It is NOT derived from validated commercial claims data.
"""

import glob
import json
import os
import shutil
import numpy as np
import pandas as pd

RANDOM_SEED = 42

PRODUCT_CATEGORIES = [
    "Electronics",
    "Home Appliances",
    "Fragile Glassware",
    "Apparel",
    "Books & Media",
    "Cosmetics & Personal Care",
    "Auto Parts",
]

PACKAGING_MATERIALS = [
    "Single-Wall Cardboard",
    "Double-Wall Cardboard",
    "Bubble-Wrapped Cardboard",
    "Wooden Crate",
    "Poly Mailer",
]

DAMAGE_SEVERITIES = ["No Damage", "Minor Damage", "Severe Damage"]

# Fragility multiplier by product category (higher = higher loss when damaged)
CATEGORY_FRAGILITY = {
    "Electronics": 0.90,
    "Home Appliances": 0.80,
    "Fragile Glassware": 1.00,
    "Apparel": 0.35,
    "Books & Media": 0.45,
    "Cosmetics & Personal Care": 0.70,
    "Auto Parts": 0.55,
}

# Protection factor by packaging material (higher = better protection, lowers loss)
PACKAGING_PROTECTION = {
    "Poly Mailer": 0.10,
    "Single-Wall Cardboard": 0.25,
    "Double-Wall Cardboard": 0.45,
    "Bubble-Wrapped Cardboard": 0.65,
    "Wooden Crate": 0.80,
}

# Typical price ranges (min, median_scale) in INR by category
CATEGORY_PRICE_PARAMS = {
    "Electronics": (1500.0, 14000.0),
    "Home Appliances": (2000.0, 12000.0),
    "Fragile Glassware": (500.0, 3500.0),
    "Apparel": (400.0, 2200.0),
    "Books & Media": (250.0, 1100.0),
    "Cosmetics & Personal Care": (350.0, 2400.0),
    "Auto Parts": (800.0, 6500.0),
}

# Typical weight ranges (mean_kg, std_kg) by category
CATEGORY_WEIGHT_PARAMS = {
    "Electronics": (2.2, 1.5),
    "Home Appliances": (9.5, 5.5),
    "Fragile Glassware": (3.2, 1.8),
    "Apparel": (1.1, 0.7),
    "Books & Media": (1.6, 1.0),
    "Cosmetics & Personal Care": (0.9, 0.6),
    "Auto Parts": (6.8, 4.2),
}


def generate_financial_loss_dataset(
    num_samples: int = 2500,
    output_path: str = "data/financial_loss.csv",
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Generate a synthetic warehouse financial loss dataset and save it as CSV.

    Parameters
    ----------
    num_samples : int
        Number of base synthetic records to generate before adding duplicates.
    output_path : str
        Destination CSV file path.
    seed : int
        Random seed for full reproducibility.

    Returns
    -------
    pd.DataFrame
        Generated dataset (including realistic missing values and duplicate rows
        so EDA and preprocessing pipelines exercise real cleaning steps).
    """
    rng = np.random.default_rng(seed)

    categories = rng.choice(
        PRODUCT_CATEGORIES,
        size=num_samples,
        p=[0.20, 0.14, 0.12, 0.20, 0.12, 0.12, 0.10],
    )
    packaging = rng.choice(
        PACKAGING_MATERIALS,
        size=num_samples,
        p=[0.30, 0.25, 0.22, 0.08, 0.15],
    )
    severities = rng.choice(
        DAMAGE_SEVERITIES,
        size=num_samples,
        p=[0.35, 0.35, 0.30],
    )

    prices = np.zeros(num_samples, dtype=float)
    weights = np.zeros(num_samples, dtype=float)
    distances = rng.uniform(15.0, 2500.0, size=num_samples)
    losses = np.zeros(num_samples, dtype=float)

    for i in range(num_samples):
        cat = categories[i]
        pack = packaging[i]
        sev = severities[i]

        min_price, med_price = CATEGORY_PRICE_PARAMS[cat]
        # Log-normal price distribution shifted by category minimum
        raw_price = min_price + med_price * np.exp(rng.normal(0.0, 0.60))
        price = float(np.clip(np.round(raw_price, 2), 200.0, 80000.0))
        prices[i] = price

        w_mean, w_std = CATEGORY_WEIGHT_PARAMS[cat]
        weight = float(np.clip(np.round(rng.normal(w_mean, w_std), 2), 0.25, 35.0))
        weights[i] = weight

        dist = float(np.round(distances[i], 1))
        distances[i] = dist

        fragility = CATEGORY_FRAGILITY[cat]
        protection = PACKAGING_PROTECTION[pack]

        # Normalized transport stress and weight stress
        dist_factor = dist / 2500.0  # 0 to 1
        weight_factor = min(weight / 25.0, 1.0)

        if sev == "No Damage":
            # Usually zero loss; rare tiny handling/re-taping cost
            if rng.random() < 0.85:
                loss_ratio = 0.0
            else:
                loss_ratio = rng.uniform(0.0, 0.025)
        elif sev == "Minor Damage":
            base_ratio = (
                0.10
                + 0.22 * fragility
                + 0.12 * (1.0 - protection)
                + 0.06 * dist_factor
                + 0.04 * weight_factor
            )
            noise = rng.normal(0.0, 0.035)
            loss_ratio = float(np.clip(base_ratio + noise, 0.03, 0.55))
        else:  # Severe Damage
            base_ratio = (
                0.42
                + 0.34 * fragility
                + 0.16 * (1.0 - protection)
                + 0.07 * dist_factor
                + 0.05 * weight_factor
            )
            noise = rng.normal(0.0, 0.045)
            loss_ratio = float(np.clip(base_ratio + noise, 0.35, 0.98))

        loss_amount = float(np.round(price * loss_ratio, 2))
        # Direct product loss must stay within [0, product_price]
        losses[i] = float(np.clip(loss_amount, 0.0, price))

    df = pd.DataFrame(
        {
            "product_price": prices,
            "package_weight": weights,
            "product_category": categories,
            "packaging_material": packaging,
            "damage_severity": severities,
            "transportation_distance": distances,
            "financial_loss": losses,
        }
    )

    # Inject a small number of realistic missing values (~1.5% in selected inputs)
    for col in ["package_weight", "packaging_material", "transportation_distance"]:
        missing_idx = rng.choice(df.index, size=int(0.015 * num_samples), replace=False)
        df.loc[missing_idx, col] = np.nan

    # Inject a small number of duplicate records (~1.5%) for cleaning demonstration
    dup_rows = df.sample(n=int(0.015 * num_samples), random_state=seed)
    df = pd.concat([df, dup_rows], ignore_index=True)

    # Shuffle rows reproducibly
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)

    print(
        f"Generated synthetic financial loss dataset at '{output_path}' "
        f"with shape {df.shape} (for demonstration purposes only)."
    )
    return df


def _polygon_area(points) -> float:
    """Compute bounding-box or polygon area from LabelMe annotation coordinates."""
    pts = np.asarray(points, dtype=float)
    if len(pts) == 2:
        return float(abs(pts[1][0] - pts[0][0]) * abs(pts[1][1] - pts[0][1]))
    x, y = pts[:, 0], pts[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))


def organize_package_images(
    raw_dir: str = "data/raw_download/extracted/corrugated-cardboard-boxes-dataset-master/dataset3_resize",
    output_dir: str = "data/images",
    area_ratio_threshold: float = 0.015,
) -> dict:
    """Organize corrugated box images into 3 severity folders using LabelMe annotations.

    Documented Labeling Protocol (non-arbitrary, annotation-grounded):
    - no_damage: 0 'damage' annotations in the paired LabelMe JSON.
    - minor_damage: Exactly 1 'damage' annotation covering < 1.5% of the 'box' area.
    - severe_damage: 2+ 'damage' annotations OR total 'damage' area >= 1.5% of 'box' area.
    """
    if not os.path.isdir(raw_dir):
        raise FileNotFoundError(f"Raw image directory not found: {raw_dir}")

    for sub in ("no_damage", "minor_damage", "severe_damage"):
        target_sub = os.path.join(output_dir, sub)
        os.makedirs(target_sub, exist_ok=True)

    counts = {"no_damage": 0, "minor_damage": 0, "severe_damage": 0}
    json_paths = sorted(glob.glob(os.path.join(raw_dir, "*.json")))

    for jp in json_paths:
        stem = os.path.splitext(os.path.basename(jp))[0]
        jpg_path = os.path.join(raw_dir, f"{stem}.jpg")
        if not os.path.exists(jpg_path):
            continue

        with open(jp, "r", encoding="utf-8") as f:
            ann = json.load(f)

        shapes = ann.get("shapes", [])
        box_area = sum(_polygon_area(s["points"]) for s in shapes if s.get("label") == "box")
        damages = [s for s in shapes if s.get("label") == "damage"]

        if len(damages) == 0:
            category = "no_damage"
        else:
            damage_area = sum(_polygon_area(s["points"]) for s in damages)
            ratio = damage_area / max(box_area, 1.0)
            if len(damages) >= 2 or ratio >= area_ratio_threshold:
                category = "severe_damage"
            else:
                category = "minor_damage"

        dest_path = os.path.join(output_dir, category, f"{stem}.jpg")
        shutil.copy2(jpg_path, dest_path)
        counts[category] += 1

    print(f"Organized {sum(counts.values())} package images into '{output_dir}': {counts}")
    return counts


if __name__ == "__main__":
    generate_financial_loss_dataset()
    raw_images_dir = (
        "data/raw_download/extracted/corrugated-cardboard-boxes-dataset-master/dataset3_resize"
    )
    if os.path.isdir(raw_images_dir):
        organize_package_images(raw_images_dir)
