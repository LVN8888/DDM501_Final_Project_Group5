import json
import os
from http.client import HTTPException as HTTPClientError
from urllib.parse import quote
from urllib.request import Request, urlopen

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel

API_DOWN_ALERT = "CreditAPIDown"
ZALO_MESSAGES = {
    "firing": "API tín dụng không phản hồi",
    "resolved": "API tín dụng đã phục hồi",
}


class Alert(BaseModel):
    status: str
    labels: dict[str, str]
    annotations: dict[str, str]


class Notification(BaseModel):
    alerts: list[Alert]


app = FastAPI(title="Alertmanager receiver")


def send_zalo_message(text: str, token: str, chat_id: str) -> None:
    request = Request(
        f"https://bot-api.zaloplatforms.com/bot{quote(token, safe=':')}/sendMessage",
        data=json.dumps({"chat_id": chat_id, "text": text[:2000]}, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=5) as response:
            result = json.load(response)
    except (OSError, HTTPClientError, ValueError):
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, "Zalo Bot API delivery failed") from None

    if not isinstance(result, dict) or result.get("ok") is not True:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, "Zalo Bot API rejected the message")


@app.post("/alerts", status_code=status.HTTP_204_NO_CONTENT)
def receive_alerts(notification: Notification) -> None:
    messages = []
    for alert in notification.alerts:
        alertname = alert.labels.get("alertname")
        instance = alert.labels.get("instance")
        event = {
            "status": alert.status,
            "alertname": alertname,
            "instance": instance,
            "summary": alert.annotations.get("summary"),
        }
        print(json.dumps(event), flush=True)
        if alertname == API_DOWN_ALERT and alert.status in ZALO_MESSAGES:
            source = f" ({instance})" if instance else ""
            messages.append(f"[{API_DOWN_ALERT}] {ZALO_MESSAGES[alert.status]}{source}")

    if not messages:
        return
    token = os.getenv("ZALO_BOT_TOKEN", "").strip()
    chat_id = os.getenv("ZALO_CHAT_ID", "").strip()
    if not token and not chat_id:
        return
    if not token or not chat_id:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Set both ZALO_BOT_TOKEN and ZALO_CHAT_ID")
    send_zalo_message("\n".join(messages), token, chat_id)
