"""End-to-end inference pipeline combining the CNN and ML regression model.

Steps:
1. Validate and preprocess the uploaded package image using OpenCV.
2. Predict damage severity class and confidence score with the saved CNN.
3. Validate user-supplied package metadata and combine it with CNN severity.
4. Transform combined features with the saved pickle preprocessor.
5. Predict estimated financial loss (clamped to [0, product_price]).
6. Generate a rule-based inspection recommendation.
"""

import json
import os
import pickle
from typing import Dict, Union

import numpy as np
import pandas as pd
import tensorflow as tf

from src.generate_dataset import PACKAGING_MATERIALS, PRODUCT_CATEGORIES
from src.preprocessing import (
    FEATURE_COLUMNS,
    load_and_preprocess_image,
    load_preprocessor,
    preprocess_image_bytes,
)
from src.recommendations import DEFAULT_CONFIDENCE_THRESHOLD, get_recommendation


class PackageDamagePredictor:
    """Loads saved CNN, tabular preprocessor, and ML regression model for inference."""

    def __init__(
        self,
        cnn_model_path: str = "models/damage_cnn.keras",
        class_labels_path: str = "models/class_labels.json",
        ml_model_path: str = "models/loss_model.pkl",
        preprocessor_path: str = "models/preprocessor.pkl",
    ) -> None:
        if not os.path.exists(cnn_model_path):
            raise FileNotFoundError(f"CNN model not found: {cnn_model_path}")
        if not os.path.exists(class_labels_path):
            raise FileNotFoundError(f"Class labels file not found: {class_labels_path}")
        if not os.path.exists(ml_model_path):
            raise FileNotFoundError(f"ML model not found: {ml_model_path}")

        self.cnn_model = tf.keras.models.load_model(cnn_model_path)
        with open(class_labels_path, "r", encoding="utf-8") as f:
            self.class_labels: Dict[str, str] = json.load(f)

        self.preprocessor = load_preprocessor(preprocessor_path)
        with open(ml_model_path, "rb") as f:
            self.loss_model = pickle.load(f)

    @staticmethod
    def validate_package_inputs(
        product_price: float,
        package_weight: float,
        product_category: str,
        packaging_material: str,
        transportation_distance: float,
    ) -> None:
        """Validate numeric ranges and categorical values before inference."""
        if product_price is None or float(product_price) <= 0:
            raise ValueError("Product price must be greater than 0 INR.")
        if package_weight is None or float(package_weight) <= 0:
            raise ValueError("Package weight must be greater than 0 kg.")
        if transportation_distance is None or float(transportation_distance) < 0:
            raise ValueError("Transportation distance cannot be negative.")
        if not product_category or product_category not in PRODUCT_CATEGORIES:
            raise ValueError(
                f"Invalid product category '{product_category}'. "
                f"Choose from: {PRODUCT_CATEGORIES}"
            )
        if not packaging_material or packaging_material not in PACKAGING_MATERIALS:
            raise ValueError(
                f"Invalid packaging material '{packaging_material}'. "
                f"Choose from: {PACKAGING_MATERIALS}"
            )

    def predict_damage(
        self, image_input: Union[str, bytes]
    ) -> Dict:
        """Preprocess image and run CNN classification."""
        rgb_display = None
        if isinstance(image_input, str):
            model_img = load_and_preprocess_image(image_input)
        elif isinstance(image_input, (bytes, bytearray)):
            rgb_display, model_img = preprocess_image_bytes(bytes(image_input))
        else:
            raise ValueError("image_input must be a file path or raw image bytes.")

        batch_input = np.expand_dims(model_img, axis=0)
        probs = self.cnn_model.predict(batch_input, verbose=0)[0]

        pred_idx = int(np.argmax(probs))
        damage_severity = self.class_labels[str(pred_idx)]
        confidence = float(probs[pred_idx])

        class_probabilities = {
            self.class_labels[str(i)]: float(probs[i]) for i in range(len(probs))
        }

        return {
            "damage_severity": damage_severity,
            "confidence": confidence,
            "class_probabilities": class_probabilities,
            "rgb_display": rgb_display,
        }

    def predict(
        self,
        image_input: Union[str, bytes],
        product_price: float,
        package_weight: float,
        product_category: str,
        packaging_material: str,
        transportation_distance: float,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    ) -> Dict:
        """Run the complete CNN + ML regression + recommendation pipeline."""
        self.validate_package_inputs(
            product_price=product_price,
            package_weight=package_weight,
            product_category=product_category,
            packaging_material=packaging_material,
            transportation_distance=transportation_distance,
        )

        # Step 1-3: Preprocess image and predict damage severity via CNN
        cnn_result = self.predict_damage(image_input)
        damage_severity = cnn_result["damage_severity"]
        confidence = cnn_result["confidence"]

        # Step 4-5: Combine CNN-predicted severity with tabular package features
        input_row = pd.DataFrame(
            [
                {
                    "product_price": float(product_price),
                    "package_weight": float(package_weight),
                    "product_category": product_category,
                    "packaging_material": packaging_material,
                    "damage_severity": damage_severity,
                    "transportation_distance": float(transportation_distance),
                }
            ],
            columns=FEATURE_COLUMNS,
        )

        # Step 6-7: Apply saved preprocessor and predict loss with saved regressor
        processed_features = self.preprocessor.transform(input_row)
        raw_loss = float(self.loss_model.predict(processed_features)[0])

        # Enforce direct product loss bounds: 0 <= loss <= product_price
        estimated_loss = float(np.clip(raw_loss, 0.0, float(product_price)))
        loss_percentage = (estimated_loss / float(product_price)) * 100.0

        # Step 8: Rule-based operational recommendation
        recommendation = get_recommendation(
            damage_severity=damage_severity,
            confidence=confidence,
            confidence_threshold=confidence_threshold,
        )

        return {
            "damage_severity": damage_severity,
            "confidence": confidence,
            "class_probabilities": cnn_result["class_probabilities"],
            "product_price": float(product_price),
            "estimated_financial_loss": round(estimated_loss, 2),
            "financial_loss_percentage": round(loss_percentage, 2),
            "recommendation": recommendation,
            "rgb_display": cnn_result["rgb_display"],
        }
