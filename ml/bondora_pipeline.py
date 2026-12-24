"""Load and score Bondora PD12 with rating-specific probability calibration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit, logit

FEATURES = (
    "issued_amount",
    "initial_loan_duration",
    "initial_interest_rate",
    "country",
    "customer_risk_rating",
)
CATEGORICAL_FEATURES = ("country", "customer_risk_rating")
RATING_COLUMN = "customer_risk_rating"
EPSILON = 1e-12


def build_calibration_specs(fitted: dict[str, tuple[str, Any]]) -> dict[str, dict[str, Any]]:
    """Convert fitted validation calibrators into a small, version-stable JSON format."""
    specifications = {}
    for rating, (method, calibrator) in fitted.items():
        if method == "Sigmoid":
            specifications[rating] = {
                "method": "sigmoid",
                "coefficient": float(calibrator.coef_[0, 0]),
                "intercept": float(calibrator.intercept_[0]),
                "input": "logit(raw_probability)",
            }
        elif method == "Isotonic":
            specifications[rating] = {
                "method": "isotonic",
                "x_thresholds": calibrator.X_thresholds_.tolist(),
                "y_thresholds": calibrator.y_thresholds_.tolist(),
                "input": "raw_probability",
            }
        else:
            specifications[rating] = {"method": "raw"}
    return specifications


class BondoraPredictionPipeline:
    """Score disbursed Bondora loans and apply a validation-selected map per rating."""

    def __init__(self, model, calibration: dict[str, Any]) -> None:
        self.model = model
        self.calibration = calibration
        if calibration.get("features") != list(FEATURES):
            raise ValueError("Calibration feature schema does not match the Bondora model inputs")
        if calibration.get("rating_column") != RATING_COLUMN:
            raise ValueError("Calibration rating column does not match the Bondora model inputs")

    @classmethod
    def from_files(cls, model_path: Path, calibration_path: Path) -> BondoraPredictionPipeline:
        from catboost import CatBoostClassifier

        model_path = Path(model_path)
        calibration_path = Path(calibration_path)
        model = CatBoostClassifier()
        model.load_model(str(model_path))
        calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
        return cls(model, calibration)

    @staticmethod
    def prepare_features(features: pd.DataFrame) -> pd.DataFrame:
        missing = [column for column in FEATURES if column not in features.columns]
        if missing:
            raise ValueError(f"Missing Bondora model inputs: {', '.join(missing)}")

        prepared = features.loc[:, list(FEATURES)].copy()
        for column in FEATURES[:3]:
            prepared[column] = pd.to_numeric(prepared[column], errors="raise")
            values = prepared[column].to_numpy(dtype=float)
            if np.isinf(values).any():
                raise ValueError(f"{column} cannot contain infinity")
        for column in CATEGORICAL_FEATURES:
            prepared[column] = prepared[column].astype("string").str.strip().replace("", pd.NA).fillna("Unknown")
            prepared[column] = prepared[column].astype(str)
        return prepared

    def predict_probabilities(self, features: pd.DataFrame) -> pd.DataFrame:
        """Return raw and calibrated PD12 values for every row, preserving its index."""
        prepared = self.prepare_features(features)
        raw = self.model.predict_proba(prepared)[:, 1]
        adjusted = raw.copy()
        methods = np.full(len(raw), "raw", dtype=object)

        ratings = prepared[RATING_COLUMN].to_numpy()
        for rating, specification in self.calibration["ratings"].items():
            mask = ratings == rating
            method = specification["method"]
            if not mask.any() or method == "raw":
                continue
            if method != "sigmoid":
                if method != "isotonic":
                    raise ValueError(f"Unsupported calibration method for {rating}: {method}")
                adjusted[mask] = np.interp(
                    raw[mask], specification["x_thresholds"], specification["y_thresholds"]
                )
            else:
                raw_logit = logit(np.clip(raw[mask], EPSILON, 1 - EPSILON))
                adjusted[mask] = expit(specification["coefficient"] * raw_logit + specification["intercept"])
            methods[mask] = method

        return pd.DataFrame(
            {"raw_pd12": raw, "calibrated_pd12": adjusted, "calibration_method": methods},
            index=features.index,
        )

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        """scikit-learn style probabilities, with rating-wise calibration as the default."""
        probability = self.predict_probabilities(features)["calibrated_pd12"].to_numpy()
        return np.column_stack((1 - probability, probability))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", type=Path, help="CSV containing Bondora model inputs")
    parser.add_argument("output_csv", type=Path, help="CSV path for raw and calibrated PD12 scores")
    parser.add_argument("--model", required=True, type=Path, help="CatBoost CBM model path")
    parser.add_argument("--calibration", required=True, type=Path, help="Rating calibration JSON path")
    args = parser.parse_args(argv)

    pipeline = BondoraPredictionPipeline.from_files(args.model, args.calibration)
    features = pd.read_csv(args.input_csv)
    predictions = pipeline.predict_probabilities(features)
    result = pd.concat([features, predictions], axis=1)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output_csv, index=False)
    print(f"Scored {len(result):,} Bondora loans to {args.output_csv}")
    print(f"Rating-specific calibration used for {(predictions['calibration_method'] != 'raw').sum():,} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
