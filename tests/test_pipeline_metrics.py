"""Retraining metrics for Prometheus through the Pushgateway."""

import os
import unittest
import urllib.error
from unittest.mock import patch

from pipeline.metrics import push, render


def result(status, champion=True):
    score = {"cost": 900, "ap": 0.21}
    return {
        "status": status,
        "dataset_rows": 1234,
        "metrics": {"challenger": score, "champion": {"cost": 1000, "ap": 0.2} if champion else None},
    }


class RenderTests(unittest.TestCase):
    def test_render_promote_result(self):
        text = render(result("promote"), duration=61.5)
        self.assertIn("retrain_promoted 1", text)
        self.assertIn('retrain_holdout_cost{model="champion"} 1000', text)
        self.assertIn('retrain_holdout_cost{model="challenger"} 900', text)
        self.assertIn('retrain_holdout_ap{model="challenger"} 0.21', text)
        self.assertIn("retrain_last_success_timestamp_seconds", text)
        self.assertIn('retrain_last_run_timestamp_seconds{status="promote"}', text)
        self.assertIn("retrain_duration_seconds 61.5", text)
        self.assertIn("retrain_dataset_rows 1234", text)
        self.assertTrue(text.endswith("\n"))

    def test_render_keep_without_champion_metrics(self):
        text = render(result("keep_champion", champion=False), duration=1)
        self.assertIn("retrain_promoted 0", text)
        self.assertNotIn('model="champion"', text)

    def test_render_rejected_has_no_success_timestamp(self):
        text = render({"status": "rejected", "metrics": None}, duration=2)
        self.assertNotIn("retrain_last_success_timestamp_seconds", text)
        self.assertIn('retrain_last_run_timestamp_seconds{status="rejected"}', text)
        self.assertNotIn("retrain_holdout_cost", text)


class HeartbeatTests(unittest.TestCase):
    def test_heartbeat_marks_an_idle_day_as_success_without_run_metrics(self):
        from pipeline.metrics import heartbeat

        text = heartbeat()
        self.assertIn('retrain_last_run_timestamp_seconds{status="no_batch"}', text)
        self.assertIn("retrain_last_success_timestamp_seconds", text)
        for name in ("retrain_duration_seconds", "retrain_dataset_rows", "retrain_holdout", "retrain_promoted"):
            self.assertNotIn(name, text)

    def test_cli_prints_heartbeat(self):
        import contextlib
        import io

        from pipeline.metrics import main

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(main(["--heartbeat"]), 0)
        self.assertIn('status="no_batch"', out.getvalue())


class PushTests(unittest.TestCase):
    def test_push_without_url_is_noop(self):
        with patch("urllib.request.urlopen") as urlopen, patch.dict(os.environ, {"PUSHGATEWAY_URL": ""}):
            push("retrain_promoted 1\n", url="")
            push("retrain_promoted 1\n")
        urlopen.assert_not_called()

    def test_push_reads_url_from_environment_at_call_time(self):
        with patch("urllib.request.urlopen") as urlopen, patch.dict(os.environ, {"PUSHGATEWAY_URL": "http://gw:9091"}):
            push("retrain_promoted 1\n")
        self.assertEqual(urlopen.call_args.args[0].full_url, "http://gw:9091/metrics/job/investor_retrain")

    def test_push_posts_to_job_keeping_other_metrics(self):
        with patch("urllib.request.urlopen") as urlopen:
            push("retrain_promoted 1\n", url="http://127.0.0.1:9091/")
        request = urlopen.call_args.args[0]
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(request.full_url, "http://127.0.0.1:9091/metrics/job/investor_retrain")
        self.assertEqual(request.data, b"retrain_promoted 1\n")

    def test_push_failure_does_not_raise(self):
        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("down")):
            with self.assertLogs("pipeline.metrics", level="WARNING"):
                push("retrain_promoted 1\n", url="http://127.0.0.1:9091")


if __name__ == "__main__":
    unittest.main()
