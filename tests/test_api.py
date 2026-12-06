import asyncio
import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from prometheus_client.parser import text_string_to_metric_families

from app.main import app, get_prediction_service
from app.schemas import ModelInfo, PredictionResponse
from app.service import MockModel, PredictionService, UnconfiguredModel, create_model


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
    response_body = b"".join(message.get("body", b"") for message in messages if message["type"] == "http.response.body")
    content_type = dict(response["headers"])[b"content-type"]
    if content_type.startswith(b"application/json"):
        return response["status"], json.loads(response_body)
    return response["status"], response_body.decode()


class FakeModel:
    def get_info(self):
        return ModelInfo(ready=True, name="test-model", version="test")

    def predict(self, features):
        return PredictionResponse(probability=0.25, model_version="test")


class ApiTests(unittest.TestCase):
    def setUp(self):
        app.dependency_overrides[get_prediction_service] = lambda: PredictionService(
            UnconfiguredModel(Path("models/model.joblib"))
        )

    def tearDown(self):
        app.dependency_overrides.clear()

    def test_health(self):
        self.assertEqual(asyncio.run(request("GET", "/health")), (200, {"status": "ok"}))

    def test_metrics_report_prediction_requests_and_model_readiness(self):
        def scrape():
            status, body = asyncio.run(request("GET", "/metrics"))
            self.assertEqual(status, 200)
            return {
                (sample.name, frozenset(sample.labels.items())): sample.value
                for family in text_string_to_metric_families(body)
                for sample in family.samples
            }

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

        before = scrape()
        self.assertEqual(before[ready], 0)
        asyncio.run(request("GET", "/health"))
        asyncio.run(request("POST", "/predict", {"features": {"example": 1}}))
        app.dependency_overrides[get_prediction_service] = lambda: PredictionService(FakeModel())
        asyncio.run(request("POST", "/predict", {"features": {"example": 1}}))
        after = scrape()

        self.assertEqual(after[ready], 1)
        self.assertEqual(after[unavailable] - before.get(unavailable, 0), 1)
        self.assertEqual(after[success] - before.get(success, 0), 1)
        self.assertEqual(after[duration_count] - before.get(duration_count, 0), 2)
        self.assertIn(target_bucket, after)
        for _, labels in after:
            self.assertNotIn(("route", "/metrics"), labels)
            self.assertNotIn(("route", "/health"), labels)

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
        self.assertEqual(body, {"probability": 0.25, "model_version": "test"})

    def test_mock_model_is_identified_in_info_and_prediction(self):
        app.dependency_overrides[get_prediction_service] = lambda: PredictionService(MockModel())
        status, info = asyncio.run(request("GET", "/model/info"))
        self.assertEqual(status, 200)
        self.assertEqual(info, {"ready": True, "name": "mock-model", "version": "mock"})
        status, body = asyncio.run(request("POST", "/predict", {"features": {"credit_amount": 2500}}))
        self.assertEqual(status, 200)
        self.assertEqual(body, {"probability": 0.25, "model_version": "mock"})

    def test_mock_model_is_enabled_by_environment(self):
        with patch.dict(os.environ, {"MOCK_MODEL": "true"}):
            self.assertIsInstance(create_model(), MockModel)

    def test_openapi_contains_routes(self):
        status, body = asyncio.run(request("GET", "/openapi.json"))
        self.assertEqual(status, 200)
        self.assertTrue({"/health", "/model/info", "/predict"}.issubset(body["paths"]))


if __name__ == "__main__":
    unittest.main()
