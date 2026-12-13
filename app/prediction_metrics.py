from collections import deque
from collections.abc import Callable, Iterator
from math import isfinite
from threading import Lock
from time import monotonic
from typing import Any

from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest
from prometheus_client.core import GaugeMetricFamily
from pydantic import BaseModel, ConfigDict, Field

from app.schemas import ModelInfo, PredictionResponse

DRIFT_WINDOW_SECONDS = 300
DRIFT_MAX_SAMPLES = 100
DRIFT_MIN_SAMPLES = 20


class FeatureBaseline(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    mean: float
    stddev: float = Field(gt=0)


class MonitoringBaseline(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    model_version: str = Field(min_length=1)
    decision_threshold: float = Field(ge=0, le=1)
    approval_rate: float = Field(ge=0, le=1)
    numeric_features: dict[str, FeatureBaseline]


class PredictionMetrics:
    def __init__(
        self,
        get_model_info: Callable[[], ModelInfo],
        baseline: MonitoringBaseline | None,
    ) -> None:
        self._get_model_info = get_model_info
        self._baseline = baseline
        self._lock = Lock()
        self._feature_samples: dict[str, deque[tuple[float, float]]] = {}
        self._registry = CollectorRegistry()
        self._pd = Histogram(
            "credit_model_pd",
            "Predicted probabilities of default for successful predictions.",
            ("model_version",),
            buckets=tuple(step / 20 for step in range(21)),
            registry=self._registry,
        )
        self._decisions = Counter(
            "credit_approval_decisions_total",
            "Prediction decisions inferred from the configured model threshold.",
            ("model_version", "decision"),
            registry=self._registry,
        )
        self._policy_decisions = Counter(
            "credit_policy_decisions_total",
            "Credit policy decisions (approve, refer, reject) returned by /predict.",
            ("rule_set_version", "decision"),
            registry=self._registry,
        )
        self._rule_hits = Counter(
            "credit_rule_hits_total",
            "Reason codes returned by /predict, one count per code.",
            ("rule_set_version", "code"),
            registry=self._registry,
        )
        self._registry.register(self)

        if baseline is not None:
            self._decisions.labels(baseline.model_version, "approved")
            self._decisions.labels(baseline.model_version, "declined")
            self._feature_samples = {
                feature: deque(maxlen=DRIFT_MAX_SAMPLES) for feature in baseline.numeric_features
            }

    def record(self, features: dict[str, Any], prediction: PredictionResponse) -> None:
        version = prediction.model_version
        self._pd.labels(version).observe(prediction.probability)
        self._policy_decisions.labels(prediction.rule_set_version, prediction.decision).inc()
        for code in prediction.reason_codes:
            self._rule_hits.labels(prediction.rule_set_version, code).inc()

        baseline = self._baseline
        if baseline is None or baseline.model_version != version:
            return

        decision = "approved" if prediction.probability < baseline.decision_threshold else "declined"
        self._decisions.labels(version, decision).inc()
        with self._lock:
            observed_at = monotonic()
            for feature, reference in baseline.numeric_features.items():
                value = features.get(feature)
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    continue
                try:
                    z_score = (value - reference.mean) / reference.stddev
                except OverflowError:
                    continue
                if isfinite(z_score):
                    self._feature_samples[feature].append((observed_at, z_score))

    def exposition(self) -> bytes:
        info = self._get_model_info()
        if info.ready and info.version:
            self._pd.labels(info.version)
        return generate_latest(self._registry)

    def collect(self) -> Iterator[GaugeMetricFamily]:
        info = self._get_model_info()
        if not info.ready or not info.version:
            return

        active = GaugeMetricFamily(
            "credit_model_active", "Version of the ready model.", labels=["model_version"]
        )
        active.add_metric([info.version], 1)
        yield active

        baseline = self._baseline
        if baseline is None or baseline.model_version != info.version:
            return

        approval = GaugeMetricFamily(
            "credit_training_approval_rate",
            "Training approval rate at the configured threshold.",
            labels=["model_version"],
        )
        approval.add_metric([info.version], baseline.approval_rate)
        yield approval

        drift = GaugeMetricFamily(
            "credit_feature_drift_z_score",
            "Recent mean feature value standardized against training statistics.",
            labels=["model_version", "feature"],
        )
        with self._lock:
            cutoff = monotonic() - DRIFT_WINDOW_SECONDS
            for feature, samples in self._feature_samples.items():
                while samples and samples[0][0] <= cutoff:
                    samples.popleft()
                if len(samples) >= DRIFT_MIN_SAMPLES:
                    # Divide first so adding large finite z-scores cannot overflow.
                    score = sum(value / len(samples) for _, value in samples)
                    drift.add_metric([info.version, feature], score)
        yield drift
