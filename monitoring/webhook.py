import json
import os
from http.client import HTTPException as HTTPClientError
from urllib.parse import quote
from urllib.request import Request, urlopen

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel

ZALO_MESSAGES = {
    "CreditAPIDown": {
        "firing": "API tín dụng không phản hồi",
        "resolved": "API tín dụng đã phục hồi",
    },
    "CreditAPIHighLatency": {
        "firing": "Độ trễ p95 của API vượt 500 ms",
        "resolved": "Cảnh báo độ trễ API đã kết thúc",
    },
    "CreditAPIHighErrorRate": {
        "firing": "Tỷ lệ lỗi HTTP 5xx của API vượt 5%",
        "resolved": "Cảnh báo tỷ lệ lỗi HTTP 5xx đã kết thúc",
    },
    "CreditServerUnreachable": {
        "firing": "Không xác nhận được API tín dụng từ bên ngoài",
        "resolved": "API tín dụng đã truy cập được từ bên ngoài",
    },
    "CreditRetrainStale": {
        "firing": "Huấn luyện lại mô hình investor không thành công trong 2 ngày",
        "resolved": "Huấn luyện lại mô hình investor đã chạy thành công trở lại",
    },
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
    api_down_enabled = os.getenv("ZALO_API_DOWN_ENABLED", "true").strip().lower() != "false"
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
        if alertname == "CreditAPIDown" and not api_down_enabled:
            continue
        message = ZALO_MESSAGES.get(alertname, {}).get(alert.status)
        if message is not None:
            source = f" ({instance})" if instance else ""
            messages.append(f"[{alertname}] {message}{source}")

    if not messages:
        return
    token = os.getenv("ZALO_BOT_TOKEN", "").strip()
    chat_id = os.getenv("ZALO_CHAT_ID", "").strip()
    if not token and not chat_id:
        return
    if not token or not chat_id:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Set both ZALO_BOT_TOKEN and ZALO_CHAT_ID")
    send_zalo_message("\n".join(messages), token, chat_id)
