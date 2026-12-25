"""Why the model scored an application high: exact SHAP values against a typical applicant.

The reference is one synthetic applicant built from training aggregates (medians and the most common
country / median rating), never a real loan. With a single reference row, SHAP values are exact Shapley
values over the six business fields (2^6 coalitions): each field's contribution is how much the probability
moves when that field takes the application's value instead of the reference's, averaged over every order
in which the fields can be switched. The reference probability plus all six contributions is the served
probability. The issue date is passed through unchanged: the model does not use it.
"""

import json
import logging
from pathlib import Path
from typing import Any

from app.schemas import Explanation, ExplanationFactor

logger = logging.getLogger(__name__)

FIELDS = (
    "issued_amount",
    "initial_loan_duration",
    "initial_interest_rate",
    "combined_income",
    "country",
    "customer_risk_rating",
)
CATEGORICAL = ("country", "customer_risk_rating")
REFERENCE_FILE = Path(__file__).with_name("explain_reference.json")
TOP_FACTORS = 3


def load_reference(bundle: dict) -> dict[str, Any]:
    """The bundle's own typical applicant, or the committed one for bundles exported before it existed."""
    reference = bundle.get("explain_reference")
    if reference is None:
        reference = json.loads(REFERENCE_FILE.read_text(encoding="utf-8"))["reference"]
    missing = set(FIELDS) - set(reference)
    if missing:
        raise ValueError(f"the explanation reference lacks {sorted(missing)}")
    return {field: reference[field] for field in FIELDS}


class ReferenceExplainer:
    """Explains one validated application row (the dict TrainedModel.validate returns)."""

    def __init__(self, pipeline: Any, reference: dict[str, Any]) -> None:
        import shap  # imported at model load, so the mock mode needs no ML packages

        self._shap = shap
        self._pipeline = pipeline
        self.reference = reference

    def explain(self, row: dict[str, Any], date: Any) -> Explanation:
        import numpy as np
        import pandas as pd

        # Categorical fields become 0 (the application's value) or 1 (the reference's) for the masker.
        choices = {field: [row[field], self.reference[field]] for field in CATEGORICAL}
        numeric = [field for field in FIELDS if field not in CATEGORICAL]

        def encode(values: dict[str, Any], categorical_code: float) -> list[float]:
            return [float(values[field]) for field in numeric] + [categorical_code] * len(CATEGORICAL)

        def probability(z: np.ndarray) -> np.ndarray:
            frame = pd.DataFrame(z[:, : len(numeric)], columns=numeric)
            for offset, field in enumerate(CATEGORICAL):
                frame[field] = [choices[field][int(code)] for code in z[:, len(numeric) + offset]]
            frame.insert(0, "loan_issued_at", pd.Timestamp(date))
            return self._pipeline.predict_proba(frame[["loan_issued_at", *FIELDS]])[:, 1]

        background = np.array([encode(self.reference, 1.0)])
        application = np.array([encode(row, 0.0)])
        masker = self._shap.maskers.Independent(background, max_samples=1)
        result = self._shap.ExactExplainer(probability, masker)(application)
        order = [*numeric, *CATEGORICAL]
        contributions = dict(zip(order, (float(v) for v in result.values[0]), strict=True))
        reference_probability = float(np.asarray(result.base_values).ravel()[0])

        ranked = sorted(contributions.items(), key=lambda item: item[1], reverse=True)
        top = [(field, value) for field, value in ranked if value > 0][:TOP_FACTORS]
        factors = [
            ExplanationFactor(
                field=field,
                value=_plain(row[field]),
                reference_value=_plain(self.reference[field]),
                contribution=value,
            )
            for field, value in top
        ]
        rest = sum(contributions.values()) - sum(value for _, value in top)
        return Explanation(
            reference_probability=reference_probability,
            top_factors=factors,
            other_contribution=rest,
        )


def _plain(value: Any) -> Any:
    """NaN (unknown income) as null, numbers as float, the rest as given."""
    if isinstance(value, float) and value != value:
        return None
    return value
