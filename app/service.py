"""Model adapters behind the API.

MOCK_MODEL=true   MockModel: a fixed answer; needs no ML packages and no model files.
MOCK_MODEL=false  TrainedModel: the investor champion in MODEL_DIR (default ``models/investor``):
                  ``manifest.json`` (committed, names the version) and ``investor_credit_risk.joblib``
                  (the bundle ``ml.export`` wrote, pulled from R2 by CI and the deploy).
                  If it cannot be loaded, the cause is logged and UnconfiguredModel reports
                  ``ready: false`` (predictions answer 503), so a deployment health check fails.
"""

import json
import logging
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from math import isfinite
from pathlib import Path
from typing import Any, Protocol

from app.prediction_metrics import FeatureBaseline, MonitoringBaseline, PredictionMetrics
from app.rules import RuleSet, decide, evaluate_rules, load_rule_set
from app.schemas import Explanation, ModelInfo, PredictionRequest, PredictionResponse, RuleLimits

logger = logging.getLogger(__name__)

MANIFEST_FILE = "manifest.json"
BUNDLE_FILE = "investor_credit_risk.joblib"
DEFAULT_MODEL_DIR = Path("models/investor")
MOCK_BASELINE = Path("monitoring/mock_baseline.json")
OPERATING_THRESHOLD_FILE = Path(__file__).with_name("operating_threshold.json")
DATE = "loan_issued_at"
CATEGORICAL = ("country", "customer_risk_rating")
MAX_DURATION_MONTHS = 180
# Bounds that keep the model's derived features (amount / income, issue month) finite and sensible.
ISSUE_YEARS = (1990, 2100)
MAX_AMOUNT = 1_000_000
MIN_INCOME = 1


class ModelNotReadyError(Exception):
    """Raised when no model is available for prediction."""


class InvalidFeaturesError(ValueError):
    """The request does not match the model's input contract."""

    def __init__(self, errors: list[str]) -> None:
        super().__init__("; ".join(errors))
        self.errors = errors


@dataclass(frozen=True)
class ModelScore:
    """What a model adapter returns; the service turns it into the API response."""

    probability: float
    model_version: str


class ModelAdapter(Protocol):
    threshold: float

    def get_info(self) -> ModelInfo: ...

    def predict(self, features: dict[str, Any]) -> ModelScore: ...


class UnconfiguredModel:
    threshold = 0.5  # never used: predict always raises

    def __init__(self, reason: str = "Model is not configured yet.") -> None:
        self.reason = reason

    def get_info(self) -> ModelInfo:
        return ModelInfo(ready=False)

    def predict(self, features: dict[str, Any]) -> ModelScore:
        raise ModelNotReadyError(self.reason)


class MockModel:
    """Fixed response for API integration while the ML model is unavailable."""

    threshold = 0.5  # as in monitoring/mock_baseline.json

    def get_info(self) -> ModelInfo:
        return ModelInfo(ready=True, name="mock-model", version="mock")

    def predict(self, features: dict[str, Any]) -> ModelScore:
        return ModelScore(probability=0.25, model_version="mock")


def _number(value: Any) -> float | None:
    """A finite int or float (not a bool), else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        return float(value) if isfinite(value) else None
    except OverflowError:
        return None


def _date(value: Any) -> datetime | None:
    """An ISO date or datetime string as a naive UTC datetime, else None."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip())
        parsed = parsed.astimezone(UTC).replace(tzinfo=None) if parsed.tzinfo else parsed
    except (ValueError, OverflowError):  # OverflowError: year 1 or 9999 shifted out of range by its offset
        return None
    return parsed if ISSUE_YEARS[0] <= parsed.year <= ISSUE_YEARS[1] else None


class TrainedModel:
    """The investor champion: the bundle written by ``ml.export`` and the version from its manifest."""

    def __init__(self, model_dir: Path, operating_threshold: float | None = None) -> None:
        """``operating_threshold``, when given, decides instead of the bundle's own threshold."""
        # Imported here, so the mock mode runs without the ML packages.
        import joblib

        self.manifest = json.loads((model_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
        bundle = joblib.load(model_dir / BUNDLE_FILE)
        self.version: str = self.manifest["model_version"]
        self.name: str = bundle.get("name", "investor-credit-risk")
        self.bundle_threshold: float = float(bundle["threshold"])
        self.threshold: float = self.bundle_threshold if operating_threshold is None else operating_threshold
        self.input_columns: list[str] = list(bundle["features"])
        self.levels: dict[str, list[str]] = bundle.get("levels") or {}
        self.monitoring: dict | None = bundle.get("monitoring")
        self.pipeline = bundle["model"]
        unknown = set(self.input_columns) - {
            DATE,
            "issued_amount",
            "initial_loan_duration",
            "initial_interest_rate",
            "combined_income",
            *CATEGORICAL,
        }
        if unknown:
            raise ValueError(f"the bundle needs inputs this API does not know: {sorted(unknown)}")
        if not self.levels or not self.monitoring:
            logger.warning(
                "Bundle %s has no levels or monitoring baseline: any category is accepted, "
                "and feature drift is not reported",
                self.version,
            )
        self.explainer = None
        try:
            from app.explain import ReferenceExplainer, load_reference

            self.explainer = ReferenceExplainer(self.pipeline, load_reference(bundle))
        except Exception as exc:  # shap missing or a bad reference: serve without explanations
            logger.warning("Bundle %s is served without explanations: %s: %s", self.version, type(exc).__name__, exc)

    def get_info(self) -> ModelInfo:
        return ModelInfo(ready=True, name=self.name, version=self.version)

    def validate(self, features: dict[str, Any]) -> dict[str, Any]:
        """The model's inputs, checked and typed; extra fields are ignored. Every problem is listed."""
        errors, row = [], {}

        def check(col: str, ok: bool, message: str, value: Any) -> None:
            if col not in features:
                errors.append(f"{col}: required")
            elif not ok:
                errors.append(f"{col}: {message}, got {features[col]!r}")
            else:
                row[col] = value

        date = _date(features.get(DATE))
        check(
            DATE,
            date is not None,
            f"must be an ISO date such as 2025-06-01, years {ISSUE_YEARS[0]} to {ISSUE_YEARS[1]}",
            date,
        )
        amount = _number(features.get("issued_amount"))
        check(
            "issued_amount",
            amount is not None and 0 < amount <= MAX_AMOUNT,
            f"must be a positive number up to {MAX_AMOUNT}",
            amount,
        )
        months = _number(features.get("initial_loan_duration"))
        check(
            "initial_loan_duration",
            months is not None and months.is_integer() and 1 <= months <= MAX_DURATION_MONTHS,
            f"must be a whole number of months from 1 to {MAX_DURATION_MONTHS}",
            months,
        )
        rate = _number(features.get("initial_interest_rate"))
        check("initial_interest_rate", rate is not None and 0 < rate < 1, "must be a fraction between 0 and 1", rate)
        income = features.get("combined_income")
        if income is None:  # absent or null: the model imputes it
            row["combined_income"] = float("nan")
        else:
            income = _number(income)
            check(
                "combined_income",
                income is not None and income >= MIN_INCOME,
                f"must be a number of at least {MIN_INCOME} or null",
                income,
            )
        for col in CATEGORICAL:
            value = features.get(col)
            text = value.strip() if isinstance(value, str) else ""
            levels = self.levels.get(col)
            if levels:
                level = next((known for known in levels if known.upper() == text.upper()), None) if text else None
                check(col, level is not None, f"must be one of {levels}", level)
            else:
                check(col, bool(text), "must be a non-empty string", text)
        if errors:
            raise InvalidFeaturesError(errors)
        return row

    def predict(self, features: dict[str, Any]) -> ModelScore:
        import pandas as pd

        row = pd.DataFrame([self.validate(features)], columns=self.input_columns)
        row[DATE] = pd.to_datetime(row[DATE])
        probability = float(self.pipeline.predict_proba(row)[0, 1])
        return ModelScore(probability=probability, model_version=self.version)

    def explain(self, features: dict[str, Any]) -> Explanation | None:
        """The fields that raised the probability, compared with the typical applicant; None without an explainer."""
        if self.explainer is None:
            return None
        row = self.validate(features)
        return self.explainer.explain(row, row[DATE])


def mock_enabled() -> bool:
    return os.getenv("MOCK_MODEL", "false").strip().lower() == "true"


def model_dir() -> Path:
    configured = os.getenv("MODEL_DIR", "").strip()
    return Path(configured) if configured else DEFAULT_MODEL_DIR


def load_operating_threshold(path: Path | None = None) -> float | None:
    """The team's decision threshold for the trained model; None (file absent or null) keeps the bundle's."""
    path = path or OPERATING_THRESHOLD_FILE
    if not path.exists():
        return None
    value = json.loads(path.read_text(encoding="utf-8")).get("threshold")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < 1:
        raise ValueError(f"{path.name}: threshold must be a number between 0 and 1 or null, got {value!r}")
    return float(value)


def create_model() -> ModelAdapter:
    if mock_enabled():
        return MockModel()
    directory = model_dir()
    try:
        # A bad threshold file leaves the model not ready, so a deployment fails its health check and rolls back.
        model = TrainedModel(directory, load_operating_threshold())
    except Exception as exc:  # missing files or packages, a pickle from other library versions
        reason = f"Model could not be loaded from {directory}: {type(exc).__name__}: {exc}"
        logger.error(reason)
        return UnconfiguredModel(reason)
    logger.info(
        "Loaded model %s from %s, decision threshold %.4f (bundle %.4f)",
        model.version,
        directory,
        model.threshold,
        model.bundle_threshold,
    )
    return model


def baseline_for(model: ModelAdapter) -> MonitoringBaseline | None:
    """MONITORING_BASELINE_PATH if set; else the mock baseline in mock mode, or the trained bundle's own."""
    configured = os.getenv("MONITORING_BASELINE_PATH", "").strip()
    if configured:
        return MonitoringBaseline.model_validate_json(Path(configured).read_bytes())
    if isinstance(model, MockModel):
        return MonitoringBaseline.model_validate_json(MOCK_BASELINE.read_bytes()) if MOCK_BASELINE.exists() else None
    if isinstance(model, TrainedModel) and model.monitoring:
        return MonitoringBaseline(
            model_version=model.version,
            decision_threshold=model.threshold,
            approval_rate=model.monitoring["approval_rate"],
            numeric_features={
                name: FeatureBaseline(**stats) for name, stats in model.monitoring["numeric_features"].items()
            },
        )
    return None


class PredictionService:
    def __init__(
        self, model: ModelAdapter, baseline: MonitoringBaseline | None = None, rule_set: RuleSet | None = None
    ) -> None:
        self._model = model
        self.rule_set = rule_set or load_rule_set()
        self.metrics = PredictionMetrics(model.get_info, baseline)

    def get_model_info(self) -> ModelInfo:
        return self._model.get_info()

    def predict(self, request: PredictionRequest) -> PredictionResponse:
        if not self._model.get_info().ready:
            raise ModelNotReadyError("Model is not configured yet.")  # the cause is in the startup log
        # TODO: Add risk level and batch scoring.
        features = request.features
        self._check(features)
        score = self._model.predict(features)
        outcome = evaluate_rules(features, self.rule_set)
        policy = decide(score.probability, self._model.threshold, outcome.hits)
        prediction = PredictionResponse(
            probability=score.probability,
            model_version=score.model_version,
            decision=policy.decision,
            reason_codes=list(policy.reason_codes),
            rules_not_evaluated=outcome.not_evaluated,
            rule_set_version=self.rule_set.version,
            threshold=self._model.threshold,
            rule_limits=RuleLimits(**self.rule_set.model_dump(exclude={"version"})),
            explanation=self._explain(features) if policy.decision == "reject" else None,
        )
        self.metrics.record(features, prediction)
        return prediction

    def _explain(self, features: dict[str, Any]) -> Explanation | None:
        """An explanation never changes the decision and never fails the request."""
        explain = getattr(self._model, "explain", None)
        if explain is None:
            return None
        try:
            return explain(features)
        except Exception:
            logger.exception("Could not explain a rejected application")
            return None

    def _check(self, features: dict[str, Any]) -> None:
        """The model's own input checks (none in mock mode)."""
        validate = getattr(self._model, "validate", None)
        if validate is not None:
            validate(features)
