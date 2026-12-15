import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch
from urllib.error import URLError

from fastapi import HTTPException

from monitoring.webhook import Notification, receive_alerts

CHAT_ID = "test.chat"
BOT_TOKEN = "123:test-token"


def notification(*alerts: tuple[str, str]) -> Notification:
    return Notification.model_validate(
        {
            "alerts": [
                {
                    "status": state,
                    "labels": {"alertname": name, "instance": "127.0.0.1:8000"},
                    "annotations": {"summary": "Cannot scrape the API"},
                }
                for state, name in alerts
            ]
        }
    )


class ZaloWebhookTests(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(
            patch.dict(
                "os.environ", {"ZALO_BOT_TOKEN": BOT_TOKEN, "ZALO_CHAT_ID": CHAT_ID, "ZALO_API_DOWN_ENABLED": "true"}
            )
        )
        self.logs = self.enterContext(redirect_stdout(io.StringIO()))
        self.urlopen = self.enterContext(patch("monitoring.webhook.urlopen"))

    def test_api_down_and_recovery_send_distinct_messages(self) -> None:
        for state, text in (("firing", "API tín dụng không phản hồi"), ("resolved", "API tín dụng đã phục hồi")):
            with self.subTest(state=state):
                self.urlopen.return_value = io.BytesIO(b'{"ok": true}')
                receive_alerts(notification((state, "CreditAPIDown")))
                request = self.urlopen.call_args.args[0]
                self.assertEqual(request.get_method(), "POST")
                self.assertEqual(request.full_url, f"https://bot-api.zaloplatforms.com/bot{BOT_TOKEN}/sendMessage")
                self.assertEqual(
                    json.loads(request.data),
                    {"chat_id": CHAT_ID, "text": f"[CreditAPIDown] {text} (127.0.0.1:8000)"},
                )
        self.assertEqual(self.urlopen.call_count, 2)

    def test_overload_and_external_alerts_send_both_states(self) -> None:
        cases = (
            ("CreditAPIHighLatency", "Độ trễ p95 của API vượt 500 ms", "Cảnh báo độ trễ API đã kết thúc"),
            (
                "CreditAPIHighErrorRate",
                "Tỷ lệ lỗi HTTP 5xx của API vượt 5%",
                "Cảnh báo tỷ lệ lỗi HTTP 5xx đã kết thúc",
            ),
            (
                "CreditServerUnreachable",
                "Không xác nhận được API tín dụng từ bên ngoài",
                "API tín dụng đã truy cập được từ bên ngoài",
            ),
        )
        for alertname, firing, resolved in cases:
            for state, text in (("firing", firing), ("resolved", resolved)):
                with self.subTest(alertname=alertname, state=state):
                    self.urlopen.return_value = io.BytesIO(b'{"ok": true}')
                    receive_alerts(notification((state, alertname)))
                    request = self.urlopen.call_args.args[0]
                    self.assertEqual(json.loads(request.data)["text"], f"[{alertname}] {text} (127.0.0.1:8000)")
        self.assertEqual(self.urlopen.call_count, 6)

    def test_retraining_stale_sends_both_states(self) -> None:
        for state, text in (
            ("firing", "Huấn luyện lại mô hình investor không thành công trong 2 ngày"),
            ("resolved", "Huấn luyện lại mô hình investor đã chạy thành công trở lại"),
        ):
            with self.subTest(state=state):
                self.urlopen.return_value = io.BytesIO(b'{"ok": true}')
                receive_alerts(notification((state, "CreditRetrainStale")))
                text_sent = json.loads(self.urlopen.call_args.args[0].data)["text"]
                self.assertTrue(text_sent.startswith(f"[CreditRetrainStale] {text}"), text_sent)

    def test_local_api_down_messages_can_be_silenced_with_an_external_monitor(self) -> None:
        with patch.dict("os.environ", {"ZALO_API_DOWN_ENABLED": "false"}):
            receive_alerts(notification(("firing", "CreditAPIDown"), ("resolved", "CreditAPIDown")))
            self.urlopen.assert_not_called()

            self.urlopen.return_value = io.BytesIO(b'{"ok": true}')
            receive_alerts(notification(("firing", "CreditAPIHighLatency")))
            self.urlopen.assert_called_once()

    def test_other_alerts_and_pending_events_are_logged(self) -> None:
        receive_alerts(notification(("firing", "CreditModelNotReady"), ("pending", "CreditAPIDown")))
        self.urlopen.assert_not_called()
        statuses = [json.loads(line)["status"] for line in self.logs.getvalue().splitlines()]
        self.assertEqual(statuses, ["firing", "pending"])

    def test_empty_settings_keep_the_log_receiver(self) -> None:
        with patch.dict("os.environ", {"ZALO_BOT_TOKEN": "", "ZALO_CHAT_ID": ""}):
            receive_alerts(notification(("firing", "CreditAPIDown")))
        self.urlopen.assert_not_called()
        self.assertEqual(json.loads(self.logs.getvalue())["alertname"], "CreditAPIDown")

    def test_partial_settings_return_error_without_sending(self) -> None:
        with patch.dict("os.environ", {"ZALO_CHAT_ID": ""}), self.assertRaises(HTTPException) as raised:
            receive_alerts(notification(("firing", "CreditAPIDown")))
        self.assertEqual(raised.exception.status_code, 503)
        self.urlopen.assert_not_called()

    def test_zalo_rejection_returns_retryable_error(self) -> None:
        self.urlopen.return_value = io.BytesIO(b'{"ok": false}')
        with self.assertRaises(HTTPException) as raised:
            receive_alerts(notification(("resolved", "CreditAPIDown")))
        self.assertEqual(raised.exception.status_code, 502)

    def test_transport_error_returns_retryable_error_without_token(self) -> None:
        self.urlopen.side_effect = URLError(f"cannot reach bot {BOT_TOKEN}")
        with self.assertRaises(HTTPException) as raised:
            receive_alerts(notification(("firing", "CreditAPIDown")))
        self.assertEqual(raised.exception.status_code, 502)
        self.assertNotIn(BOT_TOKEN, raised.exception.detail)
        self.assertNotIn(BOT_TOKEN, self.logs.getvalue())
