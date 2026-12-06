from time import perf_counter

from fastapi.routing import APIRoute
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram
from starlette.types import ASGIApp, Message, Receive, Scope, Send


registry = CollectorRegistry()
http_requests = Counter(
    "http_requests_total",
    "HTTP requests by API route and response status.",
    ("route", "status_code"),
    registry=registry,
)
http_request_duration = Histogram(
    "http_request_duration_seconds",
    "API request duration in seconds.",
    ("route",),
    registry=registry,
)
model_ready = Gauge(
    "credit_model_ready",
    "Whether the prediction service reports that its model is ready (1 or 0).",
    registry=registry,
)


class RequestMetricsMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        started_at = perf_counter()
        status_code = 500

        async def capture_status(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, capture_status)
        finally:
            route = scope.get("route")
            if isinstance(route, APIRoute) and route.path not in {"/health", "/metrics"}:
                http_requests.labels(route.path, status_code).inc()
                http_request_duration.labels(route.path).observe(perf_counter() - started_at)
