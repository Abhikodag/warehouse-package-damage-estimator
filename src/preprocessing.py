"""Image and tabular preprocessing utilities for the Warehouse Package Damage project.

Ensures identical preprocessing during training and inference, prevents
data leakage across splits (including near-duplicate image grouping),
and saves/loads the fitted tabular preprocessor using Python's pickle module.
"""

import hashlib
import os
import pickle
from collections import defaultdict
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

RANDOM_SEED = 42
IMAGE_SIZE = (128, 128)
VALID_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# Canonical folder names mapped to integer IDs and human-readable display labels
CLASS_FOLDERS = ["no_damage", "minor_damage", "severe_damage"]
FOLDER_TO_DISPLAY = {
    "no_damage": "No Damage",
    "minor_damage": "Minor Damage",
    "severe_damage": "Severe Damage",
}
DISPLAY_TO_FOLDER = {v: k for k, v in FOLDER_TO_DISPLAY.items()}

NUMERIC_FEATURES = ["product_price", "package_weight", "transportation_distance"]
CATEGORICAL_FEATURES = ["product_category", "packaging_material"]
ORDINAL_FEATURES = ["damage_severity"]
DAMAGE_SEVERITY_ORDER = [["No Damage", "Minor Damage", "Severe Damage"]]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES + ORDINAL_FEATURES
TARGET_COLUMN = "financial_loss"


def preprocess_image_array(image: np.ndarray, is_bgr: bool = True) -> np.ndarray:
    """Validate, convert to RGB, resize to 128x128, and normalize to [0, 1].

    Parameters
    ----------
    image : np.ndarray
        Raw image array (H, W, 3) or grayscale (H, W).
    is_bgr : bool
        Set True when image was loaded by OpenCV (BGR channel order).

    Returns
    -------
    np.ndarray
        Preprocessed float32 RGB image of shape (128, 128, 3) in [0.0, 1.0].
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Invalid or empty image array.")

    if image.ndim == 2:
        image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.ndim == 3 and image.shape[2] == 4:
        code = cv2.COLOR_BGRA2RGB if is_bgr else cv2.COLOR_RGBA2RGB
        image_rgb = cv2.cvtColor(image, code)
    elif image.ndim == 3 and image.shape[2] == 3:
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if is_bgr else image.copy()
    else:
        raise ValueError(f"Unsupported image shape: {image.shape}")

    resized = cv2.resize(image_rgb, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    normalized = resized.astype(np.float32) / 255.0
    return normalized


def load_and_preprocess_image(image_path: str) -> np.ndarray:
    """Load an image file from disk with OpenCV and preprocess it for the CNN."""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")

    image_bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError(f"Unable to decode image file: {image_path}")

    return preprocess_image_array(image_bgr, is_bgr=True)


def preprocess_image_bytes(file_bytes: bytes) -> Tuple[np.ndarray, np.ndarray]:
    """Decode uploaded image bytes with OpenCV and return (rgb_display, model_input).

    Returns
    -------
    tuple
        - rgb_display: uint8 RGB image for UI visualization
        - model_input: float32 (128, 128, 3) normalized array for CNN inference
    """
    if not file_bytes:
        raise ValueError("Uploaded file is empty.")

    np_buffer = np.frombuffer(file_bytes, dtype=np.uint8)
    image_bgr = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError("Invalid image file. Please upload a valid JPG, JPEG, or PNG.")

    rgb_display = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    model_input = preprocess_image_array(image_bgr, is_bgr=True)
    return rgb_display, model_input


def _compute_dhash(image_rgb_float: np.ndarray, hash_size: int = 8) -> int:
    """Compute a 64-bit difference hash (dHash) to detect near-duplicate images."""
    gray = cv2.cvtColor((image_rgb_float * 255.0).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    hash_val = 0
    for bit in diff.flatten():
        hash_val = (hash_val << 1) | int(bit)
    return hash_val


def _hamming_distance(h1: int, h2: int) -> int:
    return (h1 ^ h2).bit_count()


def _assign_near_duplicate_groups(
    hashes: List[int], labels: List[int], max_hamming: int = 4
) -> np.ndarray:
    """Cluster near-duplicate images using Union-Find so they stay in the same split."""
    n = len(hashes)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # Compare within same class (and across all images) for near-duplicates
    for i in range(n):
        for j in range(i + 1, n):
            if _hamming_distance(hashes[i], hashes[j]) <= max_hamming:
                union(i, j)

    return np.array([find(i) for i in range(n)], dtype=int)


def load_image_dataset(
    data_dir: str = "data/images",
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = RANDOM_SEED,
) -> Dict:
    """Load, deduplicate, preprocess, and group-split the image dataset.

    Preventing duplicate and near-duplicate leakage:
    1. Exact byte-level duplicates are dropped using SHA-256 digests.
    2. Near-duplicate images (dHash Hamming distance <= 4) are grouped together.
    3. Each class is split by group IDs using GroupShuffleSplit so no duplicate
       or near-duplicate cluster appears in more than one split.
    """
    images: List[np.ndarray] = []
    labels: List[int] = []
    dhashes: List[int] = []
    paths: List[str] = []

    seen_sha256 = set()
    exact_duplicates_removed = 0
    unreadable_files = 0

    for class_idx, folder_name in enumerate(CLASS_FOLDERS):
        folder_path = os.path.join(data_dir, folder_name)
        if not os.path.isdir(folder_path):
            raise FileNotFoundError(f"Expected class folder not found: {folder_path}")

        filenames = sorted(os.listdir(folder_path))
        for fname in filenames:
            if not fname.lower().endswith(VALID_IMAGE_EXTENSIONS):
                continue
            fpath = os.path.join(folder_path, fname)

            with open(fpath, "rb") as f:
                digest = hashlib.sha256(f.read()).hexdigest()
            if digest in seen_sha256:
                exact_duplicates_removed += 1
                continue
            seen_sha256.add(digest)

            try:
                img_arr = load_and_preprocess_image(fpath)
            except ValueError:
                unreadable_files += 1
                continue

            images.append(img_arr)
            labels.append(class_idx)
            dhashes.append(_compute_dhash(img_arr))
            paths.append(fpath)

    if not images:
        raise RuntimeError(f"No valid images found under '{data_dir}'.")

    X = np.array(images, dtype=np.float32)
    y = np.array(labels, dtype=np.int32)
    groups = _assign_near_duplicate_groups(dhashes, labels, max_hamming=4)

    # Split globally by near-duplicate group using StratifiedGroupKFold
    # Guarantees class balance AND zero duplicate/near-duplicate leakage across splits.
    n_test_splits = max(2, round(1.0 / test_size))
    sgkf_test = StratifiedGroupKFold(n_splits=n_test_splits, shuffle=True, random_state=seed)
    rem_idx, test_idx = next(sgkf_test.split(X, y, groups))

    n_val_splits = max(2, round((1.0 - test_size) / val_size))
    sgkf_val = StratifiedGroupKFold(n_splits=n_val_splits, shuffle=True, random_state=seed)
    tr_rel, val_rel = next(sgkf_val.split(X[rem_idx], y[rem_idx], groups[rem_idx]))
    train_idx = rem_idx[tr_rel]
    val_idx = rem_idx[val_rel]

    rng = np.random.default_rng(seed)
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)

    # Verify zero group overlap across splits
    g_train = set(groups[train_idx].tolist())
    g_val = set(groups[val_idx].tolist())
    g_test = set(groups[test_idx].tolist())
    assert g_train.isdisjoint(g_val), "Near-duplicate group leaked between train and val!"
    assert g_train.isdisjoint(g_test), "Near-duplicate group leaked between train and test!"
    assert g_val.isdisjoint(g_test), "Near-duplicate group leaked between val and test!"

    class_mapping = {
        str(idx): FOLDER_TO_DISPLAY[folder] for idx, folder in enumerate(CLASS_FOLDERS)
    }

    split_report = {
        "total_images_loaded": int(len(X)),
        "exact_duplicates_removed": int(exact_duplicates_removed),
        "unreadable_files_skipped": int(unreadable_files),
        "unique_near_dup_groups": int(len(np.unique(groups))),
        "train_count": int(len(train_idx)),
        "val_count": int(len(val_idx)),
        "test_count": int(len(test_idx)),
        "group_overlap_verified_zero": True,
    }

    return {
        "X_train": X[train_idx],
        "y_train": y[train_idx],
        "X_val": X[val_idx],
        "y_val": y[val_idx],
        "X_test": X[test_idx],
        "y_test": y[test_idx],
        "class_mapping": class_mapping,
        "split_report": split_report,
        "paths": paths,
    }


def clean_tabular_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    """Remove duplicate records and rows with missing target values."""
    initial_rows = len(df)
    duplicate_count = int(df.duplicated().sum())
    cleaned = df.drop_duplicates().copy()

    missing_target_count = int(cleaned[TARGET_COLUMN].isna().sum())
    cleaned = cleaned.dropna(subset=[TARGET_COLUMN, "product_price"]).copy()

    # Enforce valid non-negative bounds on target during cleaning
    cleaned[TARGET_COLUMN] = np.clip(
        cleaned[TARGET_COLUMN], 0.0, cleaned["product_price"]
    )
    cleaned = cleaned.reset_index(drop=True)

    report = {
        "initial_rows": int(initial_rows),
        "duplicates_removed": duplicate_count,
        "missing_target_removed": missing_target_count,
        "final_clean_rows": int(len(cleaned)),
    }
    return cleaned, report


def build_tabular_preprocessor() -> ColumnTransformer:
    """Create the scikit-learn ColumnTransformer for tabular features."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    ordinal_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "ordinal",
                OrdinalEncoder(
                    categories=DAMAGE_SEVERITY_ORDER,
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
            ("ord", ordinal_pipeline, ORDINAL_FEATURES),
        ],
        remainder="drop",
    )
    return preprocessor


def prepare_tabular_splits(
    csv_path: str = "data/financial_loss.csv",
    test_size: float = 0.20,
    val_size: float = 0.20,
    seed: int = RANDOM_SEED,
) -> Dict:
    """Load CSV, clean duplicates, split 80:20 train/test (plus validation split)."""
    raw_df = pd.read_csv(csv_path)
    clean_df, clean_report = clean_tabular_data(raw_df)

    X = clean_df[FEATURE_COLUMNS].copy()
    y = clean_df[TARGET_COLUMN].astype(float).copy()

    # 80:20 train-test split (stratified by damage_severity so class mix matches)
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=seed,
        stratify=X["damage_severity"],
    )

    # Carve a validation split from the 80% training portion for model selection
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=val_size,
        random_state=seed,
        stratify=X_train_full["damage_severity"],
    )

    return {
        "X_train": X_train.reset_index(drop=True),
        "y_train": y_train.reset_index(drop=True),
        "X_val": X_val.reset_index(drop=True),
        "y_val": y_val.reset_index(drop=True),
        "X_train_full": X_train_full.reset_index(drop=True),
        "y_train_full": y_train_full.reset_index(drop=True),
        "X_test": X_test.reset_index(drop=True),
        "y_test": y_test.reset_index(drop=True),
        "clean_report": clean_report,
    }


def save_preprocessor(
    preprocessor: ColumnTransformer, path: str = "models/preprocessor.pkl"
) -> None:
    """Persist fitted tabular preprocessor using Python's standard pickle module."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(preprocessor, f)


def load_preprocessor(path: str = "models/preprocessor.pkl") -> ColumnTransformer:
    """Load a fitted tabular preprocessor saved with pickle."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Preprocessor file not found: {path}")
    with open(path, "rb") as f:
        return pickle.load(f)
