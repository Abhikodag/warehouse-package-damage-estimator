"""Train, compare, evaluate, and save ML regression models for financial loss.

Trains Random Forest Regressor and XGBoost Regressor on the preprocessed
tabular dataset, compares them on the validation split, selects the best
model, refits on the full 80% training set, evaluates on the 20% test set,
and persists the best model and preprocessor with Python's pickle module.
"""

import json
import os
import pickle
import random
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

from src.preprocessing import (
    RANDOM_SEED,
    build_tabular_preprocessor,
    prepare_tabular_splits,
    save_preprocessor,
)


def set_seeds(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred_raw: np.ndarray,
    product_prices: np.ndarray,
) -> Tuple[Dict[str, float], np.ndarray]:
    """Clip predictions to [0, product_price] and compute MAE, MSE, RMSE, R2."""
    y_pred = np.clip(y_pred_raw, 0.0, product_prices)
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    return {"mae": mae, "mse": mse, "rmse": rmse, "r2": r2}, y_pred


def plot_model_comparison(val_results: Dict[str, Dict], output_path: str) -> None:
    """Create bar charts comparing Random Forest vs XGBoost on validation metrics."""
    models = list(val_results.keys())
    maes = [val_results[m]["mae"] for m in models]
    rmses = [val_results[m]["rmse"] for m in models]
    r2s = [val_results[m]["r2"] for m in models]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    colors = ["#2E86AB", "#F18F01"]

    axes[0].bar(models, maes, color=colors, width=0.5)
    axes[0].set_title("Validation MAE (INR) - Lower is Better")
    axes[0].set_ylabel("MAE (INR)")
    for i, v in enumerate(maes):
        axes[0].text(i, v, f"₹{v:,.0f}", ha="center", va="bottom", fontsize=9)

    axes[1].bar(models, rmses, color=colors, width=0.5)
    axes[1].set_title("Validation RMSE (INR) - Lower is Better")
    axes[1].set_ylabel("RMSE (INR)")
    for i, v in enumerate(rmses):
        axes[1].text(i, v, f"₹{v:,.0f}", ha="center", va="bottom", fontsize=9)

    axes[2].bar(models, r2s, color=colors, width=0.5)
    axes[2].set_title("Validation R² Score - Higher is Better")
    axes[2].set_ylabel("R²")
    axes[2].set_ylim(0, 1.05)
    for i, v in enumerate(r2s):
        axes[2].text(i, v, f"{v:.4f}", ha="center", va="bottom", fontsize=9)

    plt.suptitle("Financial Loss Model Comparison (Validation Set)", fontsize=13)
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_actual_vs_predicted(
    y_test: np.ndarray,
    rf_val_true: np.ndarray,
    rf_val_pred: np.ndarray,
    xgb_val_true: np.ndarray,
    xgb_val_pred: np.ndarray,
    best_model_name: str,
    best_test_pred: np.ndarray,
    output_path: str,
) -> None:
    """Plot Actual vs Predicted financial loss for validation models and final test set."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    panels = [
        ("Random Forest (Validation)", rf_val_true, rf_val_pred, "#2E86AB"),
        ("XGBoost (Validation)", xgb_val_true, xgb_val_pred, "#F18F01"),
        (f"Selected: {best_model_name} (Test Set)", y_test, best_test_pred, "#2A9D8F"),
    ]

    for ax, (title, actual, pred, color) in zip(axes, panels):
        max_val = max(float(np.max(actual)), float(np.max(pred))) * 1.05
        ax.scatter(actual, pred, alpha=0.45, s=18, color=color, edgecolors="none")
        ax.plot([0, max_val], [0, max_val], "r--", linewidth=1.2, label="Ideal Fit")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Actual Financial Loss (INR)")
        ax.set_ylabel("Predicted Financial Loss (INR)")
        ax.set_xlim(0, max_val)
        ax.set_ylim(0, max_val)
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(alpha=0.25)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def build_candidate_models(seed: int = RANDOM_SEED) -> Dict[str, object]:
    """Instantiate the two candidate regression models."""
    return {
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=250,
            max_depth=16,
            min_samples_split=4,
            min_samples_leaf=2,
            random_state=seed,
            n_jobs=-1,
        ),
        "XGBoost Regressor": XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=seed,
            n_jobs=-1,
            objective="reg:squarederror",
        ),
    }


def train_and_evaluate_ml(
    csv_path: str = "data/financial_loss.csv",
    model_output_path: str = "models/loss_model.pkl",
    preprocessor_output_path: str = "models/preprocessor.pkl",
    metrics_output_path: str = "results/ml_metrics.json",
    plots_dir: str = "results/plots",
) -> Dict:
    """Run the full ML training, validation comparison, selection, and test evaluation."""
    set_seeds(RANDOM_SEED)

    splits = prepare_tabular_splits(csv_path=csv_path, seed=RANDOM_SEED)
    X_train = splits["X_train"]
    y_train = splits["y_train"].to_numpy()
    X_val = splits["X_val"]
    y_val = splits["y_val"].to_numpy()
    X_train_full = splits["X_train_full"]
    y_train_full = splits["y_train_full"].to_numpy()
    X_test = splits["X_test"]
    y_test = splits["y_test"].to_numpy()

    # Fit preprocessor strictly on training split for validation comparison (no leakage)
    val_preprocessor = build_tabular_preprocessor()
    X_train_proc = val_preprocessor.fit_transform(X_train)
    X_val_proc = val_preprocessor.transform(X_val)

    candidates = build_candidate_models(seed=RANDOM_SEED)
    val_metrics: Dict[str, Dict[str, float]] = {}
    val_predictions: Dict[str, np.ndarray] = {}

    val_prices = X_val["product_price"].to_numpy()
    for name, model in candidates.items():
        model.fit(X_train_proc, y_train)
        raw_preds = model.predict(X_val_proc)
        metrics, clipped_preds = compute_regression_metrics(
            y_val, raw_preds, val_prices
        )
        val_metrics[name] = metrics
        val_predictions[name] = clipped_preds
        print(
            f"[Validation] {name} -> MAE: {metrics['mae']:.2f}, "
            f"RMSE: {metrics['rmse']:.2f}, R2: {metrics['r2']:.4f}"
        )

    # Select best model based on lowest validation RMSE
    best_model_name = min(val_metrics, key=lambda m: val_metrics[m]["rmse"])
    print(f"Selected best model based on validation RMSE: {best_model_name}")

    # Refit preprocessor and selected model on full 80% training data
    final_preprocessor = build_tabular_preprocessor()
    X_train_full_proc = final_preprocessor.fit_transform(X_train_full)
    X_test_proc = final_preprocessor.transform(X_test)

    final_model = build_candidate_models(seed=RANDOM_SEED)[best_model_name]
    final_model.fit(X_train_full_proc, y_train_full)

    # Evaluate final selected model on held-out 20% test set
    test_prices = X_test["product_price"].to_numpy()
    raw_test_preds = final_model.predict(X_test_proc)
    test_metrics, test_preds = compute_regression_metrics(
        y_test, raw_test_preds, test_prices
    )
    print(
        f"[Test Set] {best_model_name} -> MAE: {test_metrics['mae']:.2f}, "
        f"RMSE: {test_metrics['rmse']:.2f}, R2: {test_metrics['r2']:.4f}"
    )

    # Save fitted preprocessor and selected model using Python's standard pickle
    save_preprocessor(final_preprocessor, preprocessor_output_path)
    os.makedirs(os.path.dirname(model_output_path), exist_ok=True)
    with open(model_output_path, "wb") as f:
        pickle.dump(final_model, f)

    # Save comparison and actual-vs-predicted plots
    plot_model_comparison(
        val_metrics, os.path.join(plots_dir, "ml_model_comparison.png")
    )
    plot_actual_vs_predicted(
        y_test=y_test,
        rf_val_true=y_val,
        rf_val_pred=val_predictions["Random Forest Regressor"],
        xgb_val_true=y_val,
        xgb_val_pred=val_predictions["XGBoost Regressor"],
        best_model_name=best_model_name,
        best_test_pred=test_preds,
        output_path=os.path.join(plots_dir, "ml_actual_vs_predicted.png"),
    )

    results_summary = {
        "dataset_info": {
            "source": "Synthetic warehouse package financial loss dataset (for demonstration only)",
            "cleaning_report": splits["clean_report"],
            "train_val_split_rows": int(len(X_train)),
            "validation_rows": int(len(X_val)),
            "train_full_80pct_rows": int(len(X_train_full)),
            "test_20pct_rows": int(len(X_test)),
        },
        "validation_comparison": val_metrics,
        "selected_model": best_model_name,
        "test_performance": test_metrics,
    }

    os.makedirs(os.path.dirname(metrics_output_path), exist_ok=True)
    with open(metrics_output_path, "w", encoding="utf-8") as f:
        json.dump(results_summary, f, indent=2)

    return results_summary


if __name__ == "__main__":
    train_and_evaluate_ml()
