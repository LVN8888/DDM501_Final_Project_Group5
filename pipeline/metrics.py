"""Retraining metrics in Prometheus text format, pushed to the Pushgateway (job investor_retrain)."""

import logging
import os
import time
import urllib.error
import urllib.request

log = logging.getLogger(__name__)

JOB = "investor_retrain"
SUCCESS = {"no_batch", "already_ingested", "promote", "keep_champion"}


def render(result: dict, duration: float) -> str:
    now = time.time()
    status = result["status"]
    lines = [
        "# TYPE retrain_last_run_timestamp_seconds gauge",
        f'retrain_last_run_timestamp_seconds{{status="{status}"}} {now}',
        "# TYPE retrain_duration_seconds gauge",
        f"retrain_duration_seconds {duration}",
        "# TYPE retrain_promoted gauge",
        f"retrain_promoted {int(status == 'promote')}",
    ]
    if status in SUCCESS:
        lines.append("# TYPE retrain_last_success_timestamp_seconds gauge")
        lines.append(f"retrain_last_success_timestamp_seconds {now}")
    if result.get("dataset_rows") is not None:
        lines += ["# TYPE retrain_dataset_rows gauge", f"retrain_dataset_rows {result['dataset_rows']}"]
    scores = {name: score for name, score in (result.get("metrics") or {}).items() if score}
    for metric, key in (("retrain_holdout_cost", "cost"), ("retrain_holdout_ap", "ap")):
        if scores:
            lines.append(f"# TYPE {metric} gauge")
            lines += [f'{metric}{{model="{name}"}} {score[key]}' for name, score in scores.items()]
    return "\n".join(lines) + "\n"


def push(text: str, url: str | None = None) -> None:
    """POST replaces only the metric names sent, so the last success timestamp survives a failed run."""
    url = os.environ.get("PUSHGATEWAY_URL") if url is None else url
    if not url:
        return
    request = urllib.request.Request(
        f"{url.rstrip('/')}/metrics/job/{JOB}",
        data=text.encode(),
        method="POST",
        headers={"Content-Type": "text/plain; version=0.0.4"},
    )
    try:
        urllib.request.urlopen(request, timeout=10).close()
    except (urllib.error.URLError, OSError) as exc:
        log.warning("could not push metrics to %s: %s", url, exc)
