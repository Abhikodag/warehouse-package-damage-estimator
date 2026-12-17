"""Train and evaluate the from-scratch Keras Sequential CNN for damage classification.

Architecture (strictly matching project specification):
- Input: 128 x 128 x 3
- Conv2D(32, 3x3, relu) -> MaxPooling2D(2x2)
- Conv2D(64, 3x3, relu) -> MaxPooling2D(2x2)
- Conv2D(128, 3x3, relu) -> MaxPooling2D(2x2)
- Flatten -> Dense(128, relu) -> Dropout(0.3) -> Dense(3, softmax)
"""

import json
import os
import random
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.utils.class_weight import compute_class_weight

from src.preprocessing import CLASS_FOLDERS, FOLDER_TO_DISPLAY, RANDOM_SEED, load_image_dataset


def set_seeds(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def build_damage_cnn(num_classes: int = 3) -> tf.keras.Model:
    """Build the simple CNN from scratch using Keras Sequential API."""
    model = tf.keras.Sequential(
        [
            tf.keras.Input(shape=(128, 128, 3)),
            tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
            tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
            tf.keras.layers.Conv2D(128, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ],
        name="package_damage_cnn",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=5e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_training_curves(history: tf.keras.callbacks.History, plots_dir: str) -> None:
    """Save separate training/validation accuracy and loss graphs."""
    os.makedirs(plots_dir, exist_ok=True)
    epochs = range(1, len(history.history["accuracy"]) + 1)

    # Accuracy graph
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(epochs, history.history["accuracy"], marker="o", label="Train Accuracy")
    ax.plot(
        epochs, history.history["val_accuracy"], marker="s", label="Validation Accuracy"
    )
    ax.set_title("CNN Training and Validation Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "cnn_accuracy_curve.png"), dpi=150)
    plt.close(fig)

    # Loss graph
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(epochs, history.history["loss"], marker="o", label="Train Loss")
    ax.plot(epochs, history.history["val_loss"], marker="s", label="Validation Loss")
    ax.set_title("CNN Training and Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Sparse Categorical Cross-Entropy Loss")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "cnn_loss_curve.png"), dpi=150)
    plt.close(fig)


def plot_confusion_matrix(
    cm: np.ndarray, class_names: list, output_path: str
) -> None:
    """Save a readable confusion matrix heatmap using Matplotlib."""
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True Label",
        xlabel="Predicted Label",
        title="CNN Test Set Confusion Matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=11,
                fontweight="bold",
            )

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def train_and_evaluate_cnn(
    data_dir: str = "data/images",
    model_output_path: str = "models/damage_cnn.keras",
    labels_output_path: str = "models/class_labels.json",
    metrics_output_path: str = "results/cnn_metrics.json",
    plots_dir: str = "results/plots",
    epochs: int = 20,
    batch_size: int = 32,
) -> Dict:
    """Load deduplicated image splits, train the CNN, evaluate, and save artifacts."""
    set_seeds(RANDOM_SEED)

    dataset = load_image_dataset(data_dir=data_dir, seed=RANDOM_SEED)
    X_train, y_train = dataset["X_train"], dataset["y_train"]
    X_val, y_val = dataset["X_val"], dataset["y_val"]
    X_test, y_test = dataset["X_test"], dataset["y_test"]
    class_mapping = dataset["class_mapping"]
    display_names = [FOLDER_TO_DISPLAY[f] for f in CLASS_FOLDERS]

    print("Image dataset split report:", json.dumps(dataset["split_report"], indent=2))

    # Compute balanced class weights on training data
    unique_classes = np.unique(y_train)
    weights = compute_class_weight(
        class_weight="balanced", classes=unique_classes, y=y_train
    )
    class_weight_dict = {int(c): float(w) for c, w in zip(unique_classes, weights)}

    model = build_damage_cnn(num_classes=len(CLASS_FOLDERS))
    model.summary()

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
        verbose=1,
    )

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stopping],
        class_weight=class_weight_dict,
        verbose=1,
    )

    # Evaluate on held-out test set
    test_probs = model.predict(X_test, batch_size=batch_size, verbose=0)
    y_pred = np.argmax(test_probs, axis=1)

    test_accuracy = float(accuracy_score(y_test, y_pred))
    test_precision_weighted = float(
        precision_score(y_test, y_pred, average="weighted", zero_division=0)
    )
    test_recall_weighted = float(
        recall_score(y_test, y_pred, average="weighted", zero_division=0)
    )
    test_f1_weighted = float(
        f1_score(y_test, y_pred, average="weighted", zero_division=0)
    )
    test_precision_macro = float(
        precision_score(y_test, y_pred, average="macro", zero_division=0)
    )
    test_recall_macro = float(
        recall_score(y_test, y_pred, average="macro", zero_division=0)
    )
    test_f1_macro = float(
        f1_score(y_test, y_pred, average="macro", zero_division=0)
    )

    cm = confusion_matrix(y_test, y_pred)
    cls_report = classification_report(
        y_test,
        y_pred,
        target_names=display_names,
        output_dict=True,
        zero_division=0,
    )

    print(
        f"\n[CNN Test Set] Accuracy: {test_accuracy:.4f}, "
        f"Precision (weighted): {test_precision_weighted:.4f}, "
        f"Recall (weighted): {test_recall_weighted:.4f}, "
        f"F1 (weighted): {test_f1_weighted:.4f}"
    )

    # Persist model and class label mapping
    os.makedirs(os.path.dirname(model_output_path), exist_ok=True)
    model.save(model_output_path)

    os.makedirs(os.path.dirname(labels_output_path), exist_ok=True)
    with open(labels_output_path, "w", encoding="utf-8") as f:
        json.dump(class_mapping, f, indent=2)

    # Generate plots
    plot_training_curves(history, plots_dir)
    plot_confusion_matrix(
        cm, display_names, os.path.join(plots_dir, "cnn_confusion_matrix.png")
    )

    metrics_payload = {
        "split_report": dataset["split_report"],
        "class_mapping": class_mapping,
        "training_epochs_run": int(len(history.history["loss"])),
        "best_val_accuracy": float(max(history.history["val_accuracy"])),
        "best_val_loss": float(min(history.history["val_loss"])),
        "test_metrics": {
            "accuracy": test_accuracy,
            "precision_weighted": test_precision_weighted,
            "recall_weighted": test_recall_weighted,
            "f1_weighted": test_f1_weighted,
            "precision_macro": test_precision_macro,
            "recall_macro": test_recall_macro,
            "f1_macro": test_f1_macro,
        },
        "per_class_report": cls_report,
        "confusion_matrix": cm.tolist(),
    }

    os.makedirs(os.path.dirname(metrics_output_path), exist_ok=True)
    with open(metrics_output_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    return metrics_payload


if __name__ == "__main__":
    train_and_evaluate_cnn()
