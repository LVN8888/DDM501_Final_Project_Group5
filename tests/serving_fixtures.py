"""A champion model directory for API tests: manifest.json plus a bundle around a constant-probability model."""

import json
from pathlib import Path

import joblib
import numpy as np

from ml.config import LOAN_INPUTS, LOAN_TARGET

VERSION = "20261216T000000Z-abc1234"
APPLICANT = {
    "loan_issued_at": "2025-06-01",
    "issued_amount": 2500,
    "initial_loan_duration": 36,
    "initial_interest_rate": 0.18,
    "combined_income": 2500.0,
    "country": "Finland",
    "customer_risk_rating": "B",
}
LEVELS = {"country": ["Estonia", "Finland"], "customer_risk_rating": ["A", "AA", "B", "C", "D", "E", "F", "G", "HR"]}
MONITORING = {
    "numeric_features": {
        "issued_amount": {"mean": 2000.0, "stddev": 1000.0},
        "initial_loan_duration": {"mean": 60.0, "stddev": 20.0},
        "initial_interest_rate": {"mean": 0.18, "stddev": 0.05},
        "combined_income": {"mean": 2500.0, "stddev": 1500.0},
    },
    "approval_rate": 0.7,
}


class ConstantProbability:
    """Stands in for the calibrated pipeline: one probability; keeps the last frame it scored."""

    last_frame = None

    def __init__(self, probability: float = 0.1) -> None:
        self.probability = probability

    def predict_proba(self, frame):
        ConstantProbability.last_frame = frame.copy()
        p = np.full(len(frame), self.probability)
        return np.column_stack([1 - p, p])


# Training loans per country: Estonia has too few for the model, so THIN_COUNTRY refers it.
COUNTRY_LOANS = {"FINLAND": 5000, "ESTONIA": 150}


def write_model_dir(
    directory: Path, *, probability=0.1, levels=True, monitoring=True, country_loans=True, version=VERSION
) -> Path:
    bundle = dict(
        model=ConstantProbability(probability),
        threshold=0.25,
        cost_threshold=0.2,
        reference_ap=0.2,
        features=LOAN_INPUTS,
        target=LOAN_TARGET,
        name="Logistic SMOTENC",
    )
    if levels:
        bundle["levels"] = LEVELS
    if monitoring:
        bundle["monitoring"] = MONITORING
    if country_loans:
        bundle["country_loans"] = COUNTRY_LOANS
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, directory / "investor_credit_risk.joblib")
    manifest = {"model_version": version, "model_key": f"pipeline/investor/models/{version}/x", "sha256": "0" * 64}
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return directory
