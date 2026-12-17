"""Rule-based recommendation engine for warehouse package inspection.

Provides suggested operational actions based on CNN damage severity
predictions and confidence scores using simple conditional logic.
"""

DEFAULT_CONFIDENCE_THRESHOLD = 0.60


def get_recommendation(
    damage_severity: str,
    confidence: float,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> dict:
    """Return a suggested warehouse action based on damage severity and CNN confidence.

    Parameters
    ----------
    damage_severity : str
        Predicted damage class ("No Damage", "Minor Damage", or "Severe Damage").
    confidence : float
        CNN softmax probability for the predicted class, between 0.0 and 1.0.
    confidence_threshold : float, optional
        Minimum confidence required to trust the automated classification.

    Returns
    -------
    dict
        Dictionary containing the short action label, detailed suggested message,
        urgency level, and advisory disclaimer.
    """
    disclaimer = (
        "Suggested action for decision support only; not a guaranteed "
        "operational decision."
    )

    # Low model confidence always triggers manual inspection regardless of class.
    if confidence < confidence_threshold:
        return {
            "action": "Manual Inspection (Low Confidence)",
            "message": (
                f"CNN confidence is low ({confidence * 100:.1f}% < "
                f"{confidence_threshold * 100:.0f}% threshold). "
                "Require manual inspection before processing."
            ),
            "status": "warning",
            "disclaimer": disclaimer,
        }

    if damage_severity == "No Damage":
        return {
            "action": "Accept Package",
            "message": "Accept the package after routine inspection.",
            "status": "success",
            "disclaimer": disclaimer,
        }
    elif damage_severity == "Minor Damage":
        return {
            "action": "Inspect & Repackage",
            "message": "Inspect and consider repackaging before dispatch or storage.",
            "status": "warning",
            "disclaimer": disclaimer,
        }
    elif damage_severity == "Severe Damage":
        return {
            "action": "Hold for Manual Inspection / Possible Rejection",
            "message": (
                "Hold the package for manual inspection and possible rejection."
            ),
            "status": "error",
            "disclaimer": disclaimer,
        }
    else:
        return {
            "action": "Manual Inspection",
            "message": (
                f"Unrecognized damage category '{damage_severity}'. "
                "Require manual inspection."
            ),
            "status": "warning",
            "disclaimer": disclaimer,
        }
