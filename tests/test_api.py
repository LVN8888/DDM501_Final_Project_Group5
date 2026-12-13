import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from prometheus_client.parser import text_string_to_metric_families

from app.main import app, get_prediction_service
from app.schemas import ModelInfo
from app.service import MockModel, ModelScore, PredictionService, UnconfiguredModel, create_model

ALL_NOT_EVALUATED = [
    "NEGATIVE_BALANCE_LONG_TERM", "HIGH_LOAN_AMOUNT", "LONG_TERM_LOAN", "HIGH_INSTALMENT_NO_BUFFER",
    "UNSTABLE_INCOME", "NO_LIQUIDITY", "YOUNG_APPLICANT_REVIEW",
]


def policy_body(model_version, rules_not_evaluated, probability=0.25, decision="approve", reason_codes=()):
    return {
        "probability": probability, "model_version": model_version, "decision": decision,
        "reason_codes": list(reason_codes), "rules_not_evaluated": rules_not_evaluated,
        "rule_set_version": "RB-1.1",
    }


async def request(method: str, path: str, payload: dict | None = None):
    body = json.dumps(payload).encode() if payload is not None else b""
    messages = []
    sent = False

    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message):
        messages.append(message)

    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
        "method": method, "scheme": "http", "path": path,
        "raw_path": path.encode(), "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
        "server": ("localhost", 8000), "client": ("test", 1234), "root_path": "",
    }
    await app(scope, receive, send)
    response = next(message for message in messages if message["type"] == "http.response.start")
    response_body = b"".join(
        message.get("body", b"") for message in messages if message["type"] == "http.response.body"
    )
    content_type = dict(response["headers"])[b"content-type"]
    if content_type.startswith(b"application/json"):
        return response["status"], json.loads(response_body)
    return response["status"], response_body.decode()


def provide(service):
    """A dependency override that returns this service (a closure, not a default argument FastAPI would parse)."""
    return lambda: service


class FakeModel:
    threshold = 0.5

    def __init__(self, probability=0.25):
        self.probability = probability

    def get_info(self):
        return ModelInfo(ready=True, name="test-model", version="test")

    def predict(self, features):
        return ModelScore(self.probability, "test")


class ApiTests(unittest.TestCase):
    def setUp(self):
        app.dependency_overrides[get_prediction_service] = lambda: PredictionService(UnconfiguredModel())

    def tearDown(self):
        app.dependency_overrides.clear()

    def scrape_metrics(self):
        status, body = asyncio.run(request("GET", "/metrics"))
        self.assertEqual(status, 200)
        return {
            (sample.name, frozenset(sample.labels.items())): sample.value
            for family in text_string_to_metric_families(body)
            for sample in family.samples
        }

    def test_health(self):
        self.assertEqual(asyncio.run(request("GET", "/health")), (200, {"status": "ok"}))

    def test_metrics_report_prediction_requests_and_model_readiness(self):
        ready = ("credit_model_ready", frozenset())
        unavailable = (
            "http_requests_total",
            frozenset({("route", "/predict"), ("status_code", "503")}),
        )
        success = (
            "http_requests_total",
            frozenset({("route", "/predict"), ("status_code", "200")}),
        )
        duration_count = (
            "http_request_duration_seconds_count",
            frozenset({("route", "/predict")}),
        )
        target_bucket = (
            "http_request_duration_seconds_bucket",
            frozenset({("route", "/predict"), ("le", "0.5")}),
        )

        before = self.scrape_metrics()
        self.assertEqual(before[ready], 0)
        asyncio.run(request("GET", "/health"))
        asyncio.run(request("POST", "/predict", {"features": {"example": 1}}))
        app.dependency_overrides[get_prediction_service] = lambda: PredictionService(FakeModel())
        asyncio.run(request("POST", "/predict", {"features": {"example": 1}}))
        after = self.scrape_metrics()

        self.assertEqual(after[ready], 1)
        self.assertEqual(after[unavailable] - before.get(unavailable, 0), 1)
        self.assertEqual(after[success] - before.get(success, 0), 1)
        self.assertEqual(after[duration_count] - before.get(duration_count, 0), 2)
        self.assertIn(target_bucket, after)
        for _, labels in after:
            self.assertNotIn(("route", "/metrics"), labels)
            self.assertNotIn(("route", "/health"), labels)

    def test_model_metrics_use_the_configured_baseline_and_expire_old_drift_samples(self):
        app.dependency_overrides.clear()
        get_prediction_service.cache_clear()
        self.addCleanup(get_prediction_service.cache_clear)
        baseline_path = Path(__file__).resolve().parents[1] / "monitoring" / "mock_baseline.json"
        version = frozenset({("model_version", "mock")})
        pd_count = ("credit_model_pd_count", version)
        training_rate = ("credit_training_approval_rate", version)
        approved = ("credit_approval_decisions_total", version | {("decision", "approved")})
        drift = ("credit_feature_drift_z_score", version | {("feature", "duration")})

        with patch.dict(os.environ, {"MOCK_MODEL": "true", "MONITORING_BASELINE_PATH": str(baseline_path)}):
            with patch("app.prediction_metrics.monotonic", return_value=10):
                self.assertEqual(self.scrape_metrics()[pd_count], 0)
                asyncio.run(request("POST", "/predict", {"features": {"duration": True}}))
                for _ in range(19):
                    result = asyncio.run(request("POST", "/predict", {"features": {"duration": 30}}))
                    expected = policy_body("mock", [c for c in ALL_NOT_EVALUATED if c != "LONG_TERM_LOAN"])
                    self.assertEqual(result, (200, expected))
                self.assertNotIn(drift, self.scrape_metrics())

                asyncio.run(request("POST", "/predict", {"features": {"duration": 30}}))
                samples = self.scrape_metrics()
                self.assertEqual(samples[pd_count], 21)
                self.assertEqual(samples[approved], 21)
                self.assertEqual(samples[training_rate], 0.6)
                self.assertAlmostEqual(samples[drift], 6.0)

            with patch("app.prediction_metrics.monotonic", return_value=310):
                self.assertNotIn(drift, self.scrape_metrics())

    def test_policy_decisions_and_rule_hits_are_counted(self):
        app.dependency_overrides[get_prediction_service] = provide(PredictionService(FakeModel(0.7)))
        asyncio.run(request("POST", "/predict", {"features": {"employment": "<1", "age": 35}}))
        asyncio.run(request("POST", "/predict", {"features": {"age": 40}}))
        samples = self.scrape_metrics()

        def key(name, **labels):
            return name, frozenset({"rule_set_version": "RB-1.1", **labels}.items())

        self.assertEqual(samples[key("credit_policy_decisions_total", decision="refer")], 1)
        self.assertEqual(samples[key("credit_policy_decisions_total", decision="reject")], 1)
        self.assertEqual(samples[key("credit_rule_hits_total", code="UNSTABLE_INCOME")], 1)

    def test_model_is_not_ready(self):
        status, body = asyncio.run(request("GET", "/model/info"))
        self.assertEqual(status, 200)
        self.assertFalse(body["ready"])

    def test_prediction_returns_503_without_model(self):
        status, body = asyncio.run(request("POST", "/predict", {"features": {"example": 1}}))
        self.assertEqual(status, 503)
        self.assertEqual(body["detail"], "Model is not configured yet.")

    def test_empty_features_are_rejected(self):
        status, _ = asyncio.run(request("POST", "/predict", {"features": {}}))
        self.assertEqual(status, 422)

    def test_prediction_with_injected_model(self):
        app.dependency_overrides[get_prediction_service] = lambda: PredictionService(FakeModel())
        status, body = asyncio.run(request("POST", "/predict", {"features": {"example": 1}}))
        self.assertEqual(status, 200)
        self.assertEqual(body, policy_body("test", ALL_NOT_EVALUATED))

    def test_decision_branches(self):
        cases = [
            ({"checking_status": "< 0 DM", "duration": 30}, 0.1, "reject", ["NEGATIVE_BALANCE_LONG_TERM"]),
            ({"employment": "<1", "age": 35}, 0.7, "refer", ["UNSTABLE_INCOME"]),
            ({"age": 22}, 0.7, "refer", ["YOUNG_APPLICANT_REVIEW"]),
            ({"age": 40}, 0.7, "reject", []),
            ({"employment": "<1"}, 0.1, "approve", ["UNSTABLE_INCOME"]),
        ]
        for features, probability, decision, codes in cases:
            with self.subTest(features=features, probability=probability):
                app.dependency_overrides[get_prediction_service] = provide(PredictionService(FakeModel(probability)))
                status, body = asyncio.run(request("POST", "/predict", {"features": features}))
                self.assertEqual(status, 200)
                self.assertEqual((body["decision"], body["reason_codes"]), (decision, codes))

    def test_r0_returns_the_application(self):
        app.dependency_overrides[get_prediction_service] = lambda: PredictionService(FakeModel())
        status, body = asyncio.run(request("POST", "/predict", {"features": {"age": 17}}))
        self.assertEqual(status, 422)
        self.assertEqual(
            body["detail"],
            {"code": "INCOMPLETE_APPLICATION", "errors": ["age: must be at least 18"], "rule_set_version": "RB-1.1"},
        )

    def test_non_finite_or_huge_policy_numbers_are_returned_not_crashed(self):
        app.dependency_overrides[get_prediction_service] = provide(PredictionService(MockModel()))
        for features in ({"age": float("nan")}, {"installment_commitment": 10**400}):
            with self.subTest(features=features):
                status, body = asyncio.run(request("POST", "/predict", {"features": features}))
                self.assertEqual(status, 422)
                self.assertEqual(body["detail"]["code"], "INCOMPLETE_APPLICATION")

    def test_wrong_types_in_mock_mode_are_scored(self):
        app.dependency_overrides[get_prediction_service] = lambda: PredictionService(MockModel())
        status, body = asyncio.run(request("POST", "/predict", {"features": {"age": True, "duration": "long"}}))
        self.assertEqual(status, 200)
        self.assertEqual(body["decision"], "approve")

    def test_mock_model_is_identified_in_info_and_prediction(self):
        app.dependency_overrides[get_prediction_service] = lambda: PredictionService(MockModel())
        status, info = asyncio.run(request("GET", "/model/info"))
        self.assertEqual(status, 200)
        self.assertEqual(info, {"ready": True, "name": "mock-model", "version": "mock"})
        status, body = asyncio.run(request("POST", "/predict", {"features": {"credit_amount": 2500}}))
        self.assertEqual(status, 200)
        self.assertEqual(body, policy_body("mock", [c for c in ALL_NOT_EVALUATED if c != "HIGH_LOAN_AMOUNT"]))

    def test_mock_model_is_enabled_by_environment(self):
        with patch.dict(os.environ, {"MOCK_MODEL": "true"}):
            self.assertIsInstance(create_model(), MockModel)

    def test_missing_trained_model_is_reported_not_ready(self):
        with tempfile.TemporaryDirectory() as empty:
            with patch.dict(os.environ, {"MOCK_MODEL": "false", "MODEL_DIR": empty}):
                with self.assertLogs("app.service", "ERROR") as logs:
                    model = create_model()
        self.assertIsInstance(model, UnconfiguredModel)
        self.assertIn(empty, model.reason)
        self.assertEqual(logs.output, [f"ERROR:app.service:{model.reason}"])
        app.dependency_overrides[get_prediction_service] = lambda: PredictionService(model)
        status, info = asyncio.run(request("GET", "/model/info"))
        self.assertEqual((status, info), (200, {"ready": False, "name": None, "version": None}))
        status, body = asyncio.run(request("POST", "/predict", {"features": {"duration": 12}}))
        self.assertEqual((status, body["detail"]), (503, "Model is not configured yet."))

    def test_openapi_contains_routes(self):
        status, body = asyncio.run(request("GET", "/openapi.json"))
        self.assertEqual(status, 200)
        self.assertTrue({"/health", "/model/info", "/predict"}.issubset(body["paths"]))


if __name__ == "__main__":
    unittest.main()
