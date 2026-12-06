import json

from fastapi import FastAPI, status
from pydantic import BaseModel


class Alert(BaseModel):
    status: str
    labels: dict[str, str]
    annotations: dict[str, str]


class Notification(BaseModel):
    alerts: list[Alert]


app = FastAPI(title="Alertmanager demo receiver")


@app.post("/alerts", status_code=status.HTTP_204_NO_CONTENT)
def receive_alerts(notification: Notification) -> None:
    for alert in notification.alerts:
        event = {
            "status": alert.status,
            "alertname": alert.labels.get("alertname"),
            "instance": alert.labels.get("instance"),
            "summary": alert.annotations.get("summary"),
        }
        print(json.dumps(event), flush=True)
