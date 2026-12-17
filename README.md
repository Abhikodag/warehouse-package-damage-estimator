# Warehouse Package Damage and Financial Loss Estimator

An end-to-end Deep Learning and Machine Learning application that detects shipping package damage from uploaded images using a custom **Convolutional Neural Network (CNN)** and estimates the resulting financial loss in INR using **Machine Learning regression** and a **rule-based inspection recommendation system**, served through an interactive **Streamlit** dashboard.

> **Important Disclaimer:** The financial loss regression model is trained on a **synthetic tabular dataset** generated with simulated warehouse assumptions. It is intended for educational and demonstration purposes only — **not** validated commercial use.

---

## 1. Project Overview

In modern warehouse and logistics operations, damaged parcels must be quickly triaged to decide whether a package can be accepted, requires repackaging, or must be held for manual inspection and claims processing. Manual visual inspection alone is slow and does not automatically quantify potential monetary exposure.

This project bridges computer vision and tabular predictive analytics in a beginner-friendly, fully reproducible pipeline built strictly with standard Python, Scikit-learn, TensorFlow/Keras, XGBoost, OpenCV, Pandas, NumPy, Matplotlib, and Streamlit.

---

## 2. Problem Statement & Proposed Solution

### Problem Statement
- Incoming warehouse packages arrive with varying physical conditions (intact, minor surface tears/dents, or severe structural punctures/crushing).
- Operators need a fast way to:
  1. Classify visual package condition into **No Damage**, **Minor Damage**, or **Severe Damage**.
  2. Estimate the direct financial loss in INR based on the package's condition, declared price, weight, fragility, packaging protection, and transit distance.
  3. Receive a clear operational triage suggestion.

### Proposed Solution
A two-stage hybrid pipeline:
1. **Computer Vision Stage (CNN):** Preprocesses an uploaded package image with OpenCV (`128 × 128` RGB, normalized `[0, 1]`) and predicts damage severity + confidence score using a custom 3-block Keras Sequential CNN trained from scratch.
2. **Tabular Regression Stage (ML):** Combines the CNN-predicted damage severity with user-provided shipment attributes, transforms them using a saved Scikit-learn `ColumnTransformer`, and predicts estimated financial loss (clamped to `[0, product_price]`) using the best regression model (**Random Forest Regressor** vs **XGBoost Regressor**).
3. **Decision Support Stage:** Applies deterministic Python conditional rules to suggest an inspection action (including a low-confidence fallback requiring manual inspection).

---

## 3. How CNN Output Becomes an ML Regression Input

The two models are connected sequentially at inference time:

```text
Uploaded Package Image
        │
        ▼  (OpenCV: BGR → RGB, resize 128×128, scale /255.0)
Custom Keras CNN (damage_cnn.keras)
        │
        ├──► Confidence Score (0–1) ──────────────────────────┐
        │                                                     ▼
        └──► Predicted Damage Severity                  Rule-Based
             ("No Damage" / "Minor Damage" / "Severe Damage") Recommendations
                     │
                     ▼  (Merged with Price, Weight, Category, Packaging, Distance)
Saved Scikit-learn Preprocessor (preprocessor.pkl)
                     │
                     ▼
Saved Regression Model (loss_model.pkl)
                     │
                     ▼
Estimated Financial Loss (INR, clipped to [0, Product Price])
```

Specifically, the CNN's `argmax` class index is mapped via `models/class_labels.json` to one of `"No Damage"`, `"Minor Damage"`, or `"Severe Damage"`. This string becomes the `damage_severity` column in a single-row Pandas DataFrame alongside `product_price`, `package_weight`, `product_category`, `packaging_material`, and `transportation_distance`. The saved `preprocessor.pkl` encodes `damage_severity` ordinally (`0`, `1`, `2`), one-hot encodes `product_category` and `packaging_material`, and imputes/scales numeric features before passing the vector to `loss_model.pkl`.

---

## 4. Technologies Used

- **Language:** Python 3.12
- **Numerical & Tabular Processing:** NumPy, Pandas
- **Image Processing:** OpenCV (`opencv-python`)
- **Deep Learning:** TensorFlow, Keras (Sequential API)
- **Machine Learning:** Scikit-learn (`RandomForestRegressor`, `ColumnTransformer`, `Pipeline`), XGBoost (`XGBRegressor`)
- **Visualization:** Matplotlib
- **Web Dashboard:** Streamlit

---

## 5. Dataset Sources, Labeling & Limitations

### Image Dataset (Real-World Corrugated Parcels)
- **Source:** [`chanllon/corrugated-cardboard-boxes-dataset`](https://github.com/chanllon/corrugated-cardboard-boxes-dataset) (`dataset3_resize` subset — 922 head-on smartphone photos of courier parcels with paired LabelMe `box` and `damage` annotations).
- **Documented 3-Class Labeling Protocol (Non-Arbitrary):**
  Because the raw LabelMe annotations mark `box` and `damage` regions without built-in severity tiers, each image was categorized deterministically from its ground-truth annotations:
  - **No Damage (`no_damage/` — 578 images):** Zero `damage` annotations present.
  - **Minor Damage (`minor_damage/` — 145 images):** Exactly 1 `damage` annotation covering `< 1.5%` of the annotated `box` area.
  - **Severe Damage (`severe_damage/` — 199 images):** `2+` `damage` annotations OR total `damage` area `≥ 1.5%` of the annotated `box` area.
- **Image Deduplication & Leakage Prevention:**
  - 4 exact SHA-256 duplicate files were removed (`918` unique images retained).
  - 64-bit OpenCV difference hashes (`dHash`, Hamming distance `≤ 4`) grouped near-duplicate images into `910` clusters.
  - `StratifiedGroupKFold` split the clusters into **654 train / 132 validation / 132 test** images with verified zero cluster overlap across splits.

### Tabular Dataset (Synthetic Financial Loss)
- **Source:** Synthetically generated via `src/generate_dataset.py` (`RANDOM_SEED = 42`) with `2,537` rows (`2,500` clean rows after removing `37` duplicate records, plus simulated ~1.5% missingness in selected columns to exercise imputation).
- **Features:** `product_price` (INR), `package_weight` (kg), `product_category`, `packaging_material`, `damage_severity`, `transportation_distance` (km).
- **Target:** `financial_loss` (INR), strictly bounded to `[0, product_price]`.

### Dataset Limitations
1. **Small & Imbalanced Image Dataset:** 918 unique images (`~63%` No Damage, `~16%` Minor Damage, `~22%` Severe Damage) limits how well a small CNN trained from scratch can generalize.
2. **Low Spatial Resolution (`128 × 128`):** Small tears or punctures (`< 1.5%` of box area) lose fine visual detail when downsampled from smartphone resolution to `128 × 128` pixels.
3. **Repeated Parcel Contexts:** The source dataset photographs the same boxes across multiple faces/stages, so background cues can make classification harder on unseen parcels.
4. **Synthetic Financial Loss Data:** Loss values reflect domain-inspired heuristics rather than audited insurance or warehouse claims records.

---

## 6. Data Preprocessing

### Image Preprocessing (`src/preprocessing.py`)
1. Decode image with OpenCV and convert BGR → RGB.
2. Resize to `128 × 128` pixels (`cv2.INTER_AREA`).
3. Normalize pixel values to `[0.0, 1.0]` (`float32`).
4. Encode integer labels (`0: No Damage`, `1: Minor Damage`, `2: Severe Damage`) and save mapping to `models/class_labels.json`.
5. Deduplicate (SHA-256) and group near-duplicates (`dHash`) before splitting.

### Tabular Preprocessing (`src/preprocessing.py`)
1. Drop duplicate rows (`37` removed) before splitting to prevent leakage.
2. Separate features `X` and target `y` (`financial_loss`).
3. Perform stratified **80:20 train-test split** (`2,000` train / `500` test), plus an internal validation split (`1,600` train / `400` val) for model selection.
4. Fit `ColumnTransformer` **strictly on training data**:
   - Numeric (`product_price`, `package_weight`, `transportation_distance`): Median imputation + `StandardScaler`.
   - Nominal Categorical (`product_category`, `packaging_material`): Most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")`.
   - Ordinal (`damage_severity`): Most-frequent imputation + `OrdinalEncoder(["No Damage", "Minor Damage", "Severe Damage"])`.
5. Persist fitted pipeline as `models/preprocessor.pkl` via Python `pickle`.

---

## 7. Model Architectures & Evaluation Results

### CNN Architecture (`src/train_cnn.py`)
Built from scratch using `tf.keras.Sequential`:
- `Input(128, 128, 3)`
- `Conv2D(32, 3×3, relu)` → `MaxPooling2D(2×2)`
- `Conv2D(64, 3×3, relu)` → `MaxPooling2D(2×2)`
- `Conv2D(128, 3×3, relu)` → `MaxPooling2D(2×2)`
- `Flatten()` → `Dense(128, relu)` → `Dropout(0.3)` → `Dense(3, softmax)`
- **Training Config:** Adam (`lr=5e-4`), Sparse Categorical Cross-Entropy, Batch Size `32`, Max Epochs `20`, Early Stopping (`patience=5`, `restore_best_weights=True`), balanced class weights.

#### Actual CNN Test Set Results (132 Held-Out Images)
| Metric | Score |
| --- | --- |
| **Test Accuracy** | **55.30%** |
| **Precision (Weighted)** | 0.5198 |
| **Recall (Weighted)** | 0.5530 |
| **F1-Score (Weighted)** | 0.5332 |
| **Precision / Recall / F1 (Macro)** | 0.3925 / 0.3840 / 0.3839 |

*(Early stopping ran 11 epochs and restored weights from epoch 6; best validation loss: `1.0469`, best validation accuracy: `52.27%`.)*

### ML Regression Models (`src/train_ml.py`)
Compared on the validation split (`400` rows), then the winner was refitted on the full 80% training set (`2,000` rows) and evaluated on the 20% test set (`500` rows):

| Model | Split | MAE (INR) | MSE | RMSE (INR) | R² Score |
| --- | --- | --- | --- | --- | --- |
| **Random Forest Regressor** | Validation | **₹300.54** | **839,339.57** | **₹916.15** | **0.9680** |
| **XGBoost Regressor** | Validation | ₹347.83 | 1,246,748.34 | ₹1,116.58 | 0.9525 |
| **Random Forest Regressor (Selected)** | **Test (20%)** | **₹271.31** | **747,958.36** | **₹864.85** | **0.9732** |

---

## 8. Project Folder Structure

```text
warehouse-package-damage-estimator/
│
├── data/
│   ├── images/
│   │   ├── no_damage/
│   │   ├── minor_damage/
│   │   └── severe_damage/
│   └── financial_loss.csv
│
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb
│   ├── 02_cnn_training.ipynb
│   └── 03_ml_model_training.ipynb
│
├── models/
│   ├── damage_cnn.keras
│   ├── loss_model.pkl
│   ├── preprocessor.pkl
│   └── class_labels.json
│
├── src/
│   ├── __init__.py
│   ├── generate_dataset.py
│   ├── preprocessing.py
│   ├── run_eda.py
│   ├── train_cnn.py
│   ├── train_ml.py
│   ├── predict.py
│   └── recommendations.py
│
├── results/
│   ├── cnn_metrics.json
│   ├── eda_summary.json
│   ├── ml_metrics.json
│   └── plots/
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 9. Installation & Execution Instructions

### 1. Create and Activate Virtual Environment
```bash
cd warehouse-package-damage-estimator
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Generate Dataset, Run EDA, and Train Models (Optional — Pre-trained Artifacts Included)
```bash
python -m src.generate_dataset
python -m src.run_eda
python -m src.train_cnn
python -m src.train_ml
```

### 3. Run the Streamlit Application
```bash
streamlit run app.py
```
Then open the local URL shown in the terminal (typically `http://localhost:8501`).

---

## 10. Evaluation Visualizations

Saved plots under `results/plots/`:
- **EDA Plots:** `eda_damage_distribution.png`, `eda_price_and_loss_distributions.png`, `eda_correlation_matrix.png`, `eda_image_class_distribution.png`, `eda_sample_images.png`
- **CNN Plots:** `cnn_accuracy_curve.png`, `cnn_loss_curve.png`, `cnn_confusion_matrix.png`
- **ML Plots:** `ml_model_comparison.png`, `ml_actual_vs_predicted.png`

---

## 11. Future Improvements

1. **Higher Input Resolution & Transfer Learning:** Upgrading from a `128 × 128` scratch CNN to `224 × 224` with pretrained backbones (e.g., MobileNetV2 or EfficientNet) can dramatically improve detection of small tears and punctures.
2. **Defect Localization:** Incorporating bounding-box or segmentation heads can highlight *where* damage occurs on the parcel.
3. **Real Claims Calibration:** Replacing synthetic tabular loss data with historical warehouse insurance/return claims will calibrate financial loss predictions for production deployment.
4. **Multi-Angle Inspection:** Supporting multiple camera angles (top, side, bottom) per parcel for more reliable severity scoring.
