"""Streamlit dashboard for the Warehouse Package Damage and Financial Loss Estimator."""

import json
import os

import streamlit as st

from src.generate_dataset import PACKAGING_MATERIALS, PRODUCT_CATEGORIES
from src.predict import PackageDamagePredictor
from src.recommendations import DEFAULT_CONFIDENCE_THRESHOLD

st.set_page_config(
    page_title="Warehouse Package Damage and Financial Loss Estimator",
    page_icon="📦",
    layout="wide",
)


@st.cache_resource
def load_predictor() -> PackageDamagePredictor:
    """Load trained CNN, tabular preprocessor, and regression model once."""
    return PackageDamagePredictor(
        cnn_model_path="models/damage_cnn.keras",
        class_labels_path="models/class_labels.json",
        ml_model_path="models/loss_model.pkl",
        preprocessor_path="models/preprocessor.pkl",
    )


def load_json_if_exists(path: str):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def main() -> None:
    st.title("Warehouse Package Damage and Financial Loss Estimator")
    st.markdown(
        "Upload a package image and enter shipment details to classify package damage "
        "using a custom CNN and estimate potential direct financial loss using "
        "Machine Learning regression."
    )

    st.warning(
        "**Demonstration Disclaimer:** The financial loss regression model is trained "
        "on **synthetic data** with simulated warehouse assumptions and is intended "
        "for educational and demonstration purposes only — not validated commercial use."
    )

    # Check if trained artifacts exist before rendering interactive prediction UI
    required_artifacts = [
        "models/damage_cnn.keras",
        "models/class_labels.json",
        "models/loss_model.pkl",
        "models/preprocessor.pkl",
    ]
    missing_artifacts = [p for p in required_artifacts if not os.path.exists(p)]
    if missing_artifacts:
        st.error(
            "Trained model files are missing: "
            + ", ".join(missing_artifacts)
            + ". Please run `python -m src.train_cnn` and `python -m src.train_ml` first."
        )
        return

    predictor = load_predictor()

    tab_predict, tab_performance = st.tabs(
        ["Package Inspection & Loss Estimator", "Model Evaluation & Performance"]
    )

    with tab_predict:
        col_input, col_output = st.columns([1, 1.15], gap="large")

        with col_input:
            st.subheader("1. Package & Shipment Inputs")
            uploaded_file = st.file_uploader(
                "Upload Package Image (JPG, JPEG, or PNG)",
                type=["jpg", "jpeg", "png"],
            )

            product_price = st.number_input(
                "Product Price (INR ₹)",
                min_value=1.0,
                max_value=500000.0,
                value=5000.0,
                step=100.0,
                help="Declared retail or replacement value of the product in INR.",
            )

            package_weight = st.number_input(
                "Package Weight (kg)",
                min_value=0.05,
                max_value=500.0,
                value=2.5,
                step=0.1,
            )

            product_category = st.selectbox(
                "Product Category",
                options=PRODUCT_CATEGORIES,
                index=0,
            )

            packaging_material = st.selectbox(
                "Packaging Material",
                options=PACKAGING_MATERIALS,
                index=0,
            )

            transportation_distance = st.number_input(
                "Transportation Distance (km)",
                min_value=0.0,
                max_value=20000.0,
                value=450.0,
                step=10.0,
            )

            analyze_clicked = st.button(
                "Analyze Package", type="primary", width="stretch"
            )

        with col_output:
            st.subheader("2. Inspection & Loss Estimation Results")
            if not analyze_clicked:
                st.info(
                    "Upload a package image, fill in the shipment details, and click "
                    "**Analyze Package** to view predictions."
                )
            else:
                if uploaded_file is None:
                    st.error("Please upload a package image (JPG, JPEG, or PNG) first.")
                else:
                    try:
                        image_bytes = uploaded_file.getvalue()
                        result = predictor.predict(
                            image_input=image_bytes,
                            product_price=product_price,
                            package_weight=package_weight,
                            product_category=product_category,
                            packaging_material=packaging_material,
                            transportation_distance=transportation_distance,
                            confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
                        )

                        img_col, metrics_col = st.columns([1, 1.1])
                        with img_col:
                            st.image(
                                result["rgb_display"],
                                caption="Uploaded Package Image",
                                width="stretch",
                            )

                        with metrics_col:
                            st.metric(
                                "Predicted Damage Category",
                                result["damage_severity"],
                            )
                            st.metric(
                                "CNN Confidence Score",
                                f"{result['confidence'] * 100:.1f}%",
                            )
                            st.metric(
                                "Estimated Financial Loss (INR)",
                                f"₹{result['estimated_financial_loss']:,.2f}",
                            )
                            st.metric(
                                "Financial Loss Percentage",
                                f"{result['financial_loss_percentage']:.1f}%",
                            )

                        st.markdown("#### Class Probabilities")
                        prob_cols = st.columns(len(result["class_probabilities"]))
                        for col, (cls_name, prob) in zip(
                            prob_cols, result["class_probabilities"].items()
                        ):
                            col.metric(cls_name, f"{prob * 100:.1f}%")

                        rec = result["recommendation"]
                        st.markdown("#### Recommended Action")
                        if rec["status"] == "success":
                            st.success(f"**{rec['action']}** — {rec['message']}")
                        elif rec["status"] == "warning":
                            st.warning(f"**{rec['action']}** — {rec['message']}")
                        else:
                            st.error(f"**{rec['action']}** — {rec['message']}")

                        st.caption(rec["disclaimer"])

                    except ValueError as exc:
                        st.error(f"Input validation error: {exc}")
                    except Exception as exc:
                        st.error(f"Could not analyze package: {exc}")

    with tab_performance:
        st.subheader("Saved Model Evaluation Results")
        cnn_metrics = load_json_if_exists("results/cnn_metrics.json")
        ml_metrics = load_json_if_exists("results/ml_metrics.json")

        st.markdown("### 1. CNN Image Classification Performance (Test Set)")
        if cnn_metrics is None:
            st.info("CNN evaluation results not found (`results/cnn_metrics.json`).")
        else:
            tm = cnn_metrics["test_metrics"]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Test Accuracy", f"{tm['accuracy'] * 100:.2f}%")
            c2.metric("Precision (Weighted)", f"{tm['precision_weighted']:.4f}")
            c3.metric("Recall (Weighted)", f"{tm['recall_weighted']:.4f}")
            c4.metric("F1-Score (Weighted)", f"{tm['f1_weighted']:.4f}")

            split_info = cnn_metrics.get("split_report", {})
            st.caption(
                f"Total deduplicated images: {split_info.get('total_images_loaded', 'N/A')} | "
                f"Train: {split_info.get('train_count', 'N/A')} | "
                f"Val: {split_info.get('val_count', 'N/A')} | "
                f"Test: {split_info.get('test_count', 'N/A')} | "
                f"Epochs run: {cnn_metrics.get('training_epochs_run', 'N/A')}"
            )

            p_cols = st.columns(3)
            plot_files = [
                ("results/plots/cnn_accuracy_curve.png", "Training & Validation Accuracy"),
                ("results/plots/cnn_loss_curve.png", "Training & Validation Loss"),
                ("results/plots/cnn_confusion_matrix.png", "Test Confusion Matrix"),
            ]
            for col, (path, caption) in zip(p_cols, plot_files):
                if os.path.exists(path):
                    col.image(path, caption=caption, width="stretch")

        st.divider()
        st.markdown("### 2. Financial Loss Regression Performance (Synthetic Data)")
        if ml_metrics is None:
            st.info("ML evaluation results not found (`results/ml_metrics.json`).")
        else:
            val_comp = ml_metrics["validation_comparison"]
            selected = ml_metrics["selected_model"]
            test_perf = ml_metrics["test_performance"]

            st.markdown(f"**Selected Best Model (by Validation RMSE):** `{selected}`")
            t1, t2, t3, t4 = st.columns(4)
            t1.metric("Test MAE", f"₹{test_perf['mae']:,.2f}")
            t2.metric("Test MSE", f"{test_perf['mse']:,.2f}")
            t3.metric("Test RMSE", f"₹{test_perf['rmse']:,.2f}")
            t4.metric("Test R² Score", f"{test_perf['r2']:.4f}")

            st.markdown("#### Validation Comparison (Random Forest vs XGBoost)")
            st.dataframe(
                [
                    {
                        "Model": model_name,
                        "Val MAE (INR)": round(vals["mae"], 2),
                        "Val MSE": round(vals["mse"], 2),
                        "Val RMSE (INR)": round(vals["rmse"], 2),
                        "Val R²": round(vals["r2"], 4),
                    }
                    for model_name, vals in val_comp.items()
                ],
                width="stretch",
                hide_index=True,
            )

            ml_cols = st.columns(2)
            if os.path.exists("results/plots/ml_model_comparison.png"):
                ml_cols[0].image(
                    "results/plots/ml_model_comparison.png",
                    caption="Validation Model Comparison",
                    width="stretch",
                )
            if os.path.exists("results/plots/ml_actual_vs_predicted.png"):
                ml_cols[1].image(
                    "results/plots/ml_actual_vs_predicted.png",
                    caption="Actual vs Predicted Financial Loss",
                    width="stretch",
                )


if __name__ == "__main__":
    main()
