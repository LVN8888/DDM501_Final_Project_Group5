"""Model adapters behind the API.

MOCK_MODEL=true   MockModel: a fixed answer; needs no ML packages and no model files.
MOCK_MODEL=false  TrainedModel: the investor champion in MODEL_DIR (default ``models/investor``):
                  ``manifest.json`` (committed, names the version) and ``investor_credit_risk.joblib``
                  (the bundle ``ml.export`` wrote, pulled from R2 by CI and the deploy).
                  If it cannot be loaded, the cause is logged and UnconfiguredModel reports
                  ``ready: false`` (predictions answer 503), so a deployment health check fails.
SurvivalModel is separate from both and answers only under ``/survival``.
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
from app.schemas import (
    BondoraFourFeatureResponse,
    BondoraPredictionRequest,
    BondoraPredictionResponse,
    ModelInfo,
    PredictionRequest,
    PredictionResponse,
    RuleLimits,
)

logger = logging.getLogger(__name__)

MANIFEST_FILE = "manifest.json"
BUNDLE_FILE = "investor_credit_risk.joblib"
DEFAULT_MODEL_DIR = Path("models/investor")
DEFAULT_SURVIVAL_MODEL = Path("models/survival/survival_credit_risk.joblib")
MOCK_BASELINE = Path("monitoring/mock_baseline.json")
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

    def __init__(self, model_dir: Path) -> None:
        # Imported here, so the mock mode runs without the ML packages.
        import joblib

        self.manifest = json.loads((model_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
        bundle = joblib.load(model_dir / BUNDLE_FILE)
        self.version: str = self.manifest["model_version"]
        self.name: str = bundle.get("name", "investor-credit-risk")
        self.threshold: float = float(bundle["threshold"])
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
        return ModelScore(probability=self._score(row), model_version=self.version)

    def _score(self, row) -> float:
        return float(self.pipeline.predict_proba(row)[0, 1])


class SurvivalModel(TrainedModel):
    """The survival XGBoost blended with a Logistic: the bundle experiments/survival_model.py writes.

    It takes the same inputs as the champion. A missing rating must stay an error: the model would score it like AA.
    """

    def __init__(self, path: Path) -> None:
        import joblib

        self.bundle = joblib.load(path)
        self.version = f"survival-blend-{self.bundle['report']['saved_model']['snapshot']}"
        self.name = self.bundle["name"]
        self.threshold = float(self.bundle["cost_threshold"])
        self.input_columns = list(self.bundle["features"])
        self.levels = self.bundle["levels"]

    def _score(self, row) -> float:
        from ml.survival import predict_pd

        return float(predict_pd(self.bundle, row)[0])


def validate_bondora_features(features: dict[str, Any], include_rating: bool) -> None:
    errors = []
    for column in ("issued_amount", "initial_loan_duration", "initial_interest_rate"):
        value = features.get(column)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value <= 0:
            errors.append(f"{column}: must be a positive finite number")
    columns = ("country", "customer_risk_rating") if include_rating else ("country",)
    for column in columns:
        value = features.get(column)
        if not isinstance(value, str) or not value.strip():
            errors.append(f"{column}: must be a non-empty string")
    if errors:
        raise InvalidFeaturesError(errors)


class BondoraPredictionService:
    """Bondora PD12 scoring without the German Credit application policy rules."""

    def __init__(self, model_path: Path, calibration_path: Path) -> None:
        from ml.bondora_pipeline import BondoraPredictionPipeline

        self.pipeline = BondoraPredictionPipeline.from_files(model_path, calibration_path)
        self.version = "bondora-ratingwise-v1"

    def predict(self, request: BondoraPredictionRequest) -> BondoraPredictionResponse:
        import pandas as pd

        validate_bondora_features(request.features, include_rating=True)
        try:
            predictions = self.pipeline.predict_probabilities(pd.DataFrame([request.features]))
        except (ValueError, TypeError) as exc:
            raise InvalidFeaturesError([str(exc)]) from exc
        row = predictions.iloc[0]
        return BondoraPredictionResponse(
            raw_pd12=float(row["raw_pd12"]),
            calibrated_pd12=float(row["calibrated_pd12"]),
            calibration_method=str(row["calibration_method"]),
            model_version=self.version,
        )

    def get_info(self) -> ModelInfo:
        return ModelInfo(ready=True, name="CatBoost Bondora PD12", version=self.version)


class BondoraFourFeatureService:
    """XGBoost with the original training preprocessing and native model format."""

    def __init__(self, model_path: Path, preprocessing_path: Path) -> None:
        import xgboost as xgb

        self.preprocessing = json.loads(preprocessing_path.read_text(encoding="utf-8"))
        self.model = xgb.Booster()
        self.model.load_model(model_path)

    def predict(self, request: BondoraPredictionRequest) -> BondoraFourFeatureResponse:
        import numpy as np
        import xgboost as xgb

        features = request.features
        validate_bondora_features(features, include_rating=False)
        numeric = np.array([[features[name] for name in self.preprocessing["features"][:3]]], dtype=float)
        numeric = (numeric - self.preprocessing["mean"]) / self.preprocessing["scale"]
        country = features["country"].strip()
        one_hot = np.array([[float(country == item) for item in self.preprocessing["countries"]]])
        probability = float(self.model.predict(xgb.DMatrix(np.column_stack((numeric, one_hot))))[0])
        return BondoraFourFeatureResponse(probability=probability, model_version="bondora-xgboost-4-v1")

    def get_info(self) -> ModelInfo:
        return ModelInfo(ready=True, name="XGBoost Bondora 4 biến", version="bondora-xgboost-4-v1")


def mock_enabled() -> bool:
    return os.getenv("MOCK_MODEL", "false").strip().lower() == "true"


def model_dir() -> Path:
    configured = os.getenv("MODEL_DIR", "").strip()
    return Path(configured) if configured else DEFAULT_MODEL_DIR


def create_bondora_service() -> BondoraPredictionService:
    default_dir = Path(__file__).resolve().parent / "bondora_assets"
    model_path = Path(os.getenv("BONDORA_MODEL_PATH", str(default_dir / "bondora_catboost_rating.cbm")))
    calibration_path = Path(os.getenv(
        "BONDORA_CALIBRATION_PATH", str(default_dir / "ratingwise_calibrators.json")
    ))
    return BondoraPredictionService(model_path, calibration_path)


def create_bondora_four_feature_service() -> BondoraFourFeatureService:
    asset_dir = Path(__file__).resolve().parent / "bondora_assets"
    model = Path(os.getenv("BONDORA_XGB_MODEL_PATH", str(asset_dir / "xgboost_4_features.ubj")))
    preprocessing = Path(os.getenv(
        "BONDORA_XGB_PREPROCESSING_PATH", str(asset_dir / "xgboost_4_features_preprocessing.json")
    ))
    return BondoraFourFeatureService(model, preprocessing)


def create_survival_model() -> SurvivalModel:
    return SurvivalModel(Path(os.getenv("SURVIVAL_MODEL_PATH", "").strip() or DEFAULT_SURVIVAL_MODEL))


def create_model() -> ModelAdapter:
    if mock_enabled():
        return MockModel()
    directory = model_dir()
    try:
        model = TrainedModel(directory)
    except Exception as exc:  # missing files or packages, a pickle from other library versions
        reason = f"Model could not be loaded from {directory}: {type(exc).__name__}: {exc}"
        logger.error(reason)
        return UnconfiguredModel(reason)
    logger.info("Loaded model %s from %s", model.version, directory)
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
        # TODO: Add risk level, batch scoring and SHAP explanations.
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
        )
        self.metrics.record(features, prediction)
        return prediction

    def _check(self, features: dict[str, Any]) -> None:
        """The model's own input checks (none in mock mode)."""
        validate = getattr(self._model, "validate", None)
        if validate is not None:
            validate(features)
