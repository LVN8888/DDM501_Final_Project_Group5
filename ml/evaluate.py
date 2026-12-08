"""Evaluate the model in models/ on the held-out test split.  `make evaluate`; CI runs it after `make pull-model`.

1. Re-create the 80/20 split with the seed recorded in metadata.json and check that the test rows
   are exactly the ones held out at training time (sha256 fingerprint).
2. Score the test rows once with the saved threshold: ROC-AUC, recall on bad, business cost,
   and the cost of the trivial policies (approve everyone / reject everyone).
3. Gates (exit code 1 if any fails, so CI blocks the release):
     quality   test ROC-AUC >= 0.70, test recall(bad) >= 0.60, test cost below the trivial policy
     fairness  out-of-fold gaps recorded by ml.train: sex (rows where it is known) and age group.
               The test groups are too small to gate on (about 30 applicants under 25), so
               test fairness is reported with 95% intervals but not gated.
4. Write reports/evaluation.json and reports/evaluation.md (also shown in the CI job summary).
"""

from __future__ import annotations

import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import joblib
import pandas as pd

from ml.config import FAIRNESS_EXCLUDE_GROUPS, MODELS_DIR, REPORTS_DIR, SENSITIVE, TARGET, Settings
from ml.data import add_sensitive_attributes, encode_target, fingerprint, load_german_credit, split
from ml.metrics import baseline_costs, classification_metrics, group_fairness
from ml.train import METADATA_FILE, MODEL_FILE


class EvaluationError(RuntimeError):
    """The model cannot be evaluated (missing files, different test rows)."""


def evaluate(model, metadata: dict, df: pd.DataFrame, settings: Settings | None = None) -> dict:
    settings = settings or Settings()
    trained = metadata["settings"]
    split_settings = Settings(seed=trained["seed"], test_size=trained["test_size"])
    _, test_df = split(add_sensitive_attributes(df), split_settings)
    if fingerprint(test_df) != metadata["data"]["test_fingerprint"]:
        raise EvaluationError("the test rows differ from the ones held out at training time (data or split changed)")

    y_test = encode_target(test_df[TARGET])
    proba = model.predict_proba(test_df)[:, 1]
    threshold = metadata["decision"]["threshold"]
    cost_fn, cost_fp = metadata["decision"]["cost_false_negative"], metadata["decision"]["cost_false_positive"]
    test = classification_metrics(y_test, proba, threshold, cost_fn, cost_fp)
    trivial = baseline_costs(y_test, cost_fn, cost_fp)
    y_pred = (proba >= threshold).astype(int)
    test_fairness = {
        col: group_fairness(y_test, y_pred, test_df[col], FAIRNESS_EXCLUDE_GROUPS.get(col)) for col in SENSITIVE
    }

    gates = [
        gate("test ROC-AUC", test["roc_auc"], ">=", settings.min_roc_auc),
        gate("test recall on bad", test["recall_bad"], ">=", settings.min_recall_bad),
        gate("test cost per applicant vs best trivial policy", test["business_cost"], "<", trivial["to_beat"]),
    ]
    for col, limits in settings.fairness_gates.items():
        oof = metadata["cv"]["fairness"][col]
        gates.append(
            gate(f"OOF demographic parity difference, {col}", oof["demographic_parity_difference"], "<=",
                 limits["max_demographic_parity_difference"])
        )
        gates.append(
            gate(f"OOF equalized odds difference, {col}", oof["equalized_odds_difference"], "<=",
                 limits["max_equalized_odds_difference"])
        )

    return {
        "model_version": metadata["model_version"],
        "evaluated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "passed": all(g["passed"] for g in gates),
        "gates": gates,
        "test": test,
        "trivial_policies": trivial,
        "fairness_test": test_fairness,
        "fairness_oof": metadata["cv"]["fairness"],
        "cv": {k: metadata["cv"][k] for k in ("fold_roc_auc_mean", "fold_roc_auc_std", "oof")},
    }


def gate(name: str, value: float, op: str, limit: float) -> dict:
    passed = {">=": value >= limit, "<=": value <= limit, "<": value < limit}[op]
    return {"name": name, "value": float(value), "rule": f"{op} {limit:g}", "passed": bool(passed)}


def to_markdown(report: dict) -> str:
    test, trivial = report["test"], report["trivial_policies"]
    lines = [
        f"## Model evaluation: `{report['model_version']}` {'PASSED' if report['passed'] else 'FAILED'}",
        "",
        "| Gate | Value | Rule | Result |",
        "|---|---|---|---|",
        *[f"| {g['name']} | {g['value']:.3f} | {g['rule']} | {'pass' if g['passed'] else '**FAIL**'} |"
          for g in report["gates"]],
        "",
        f"Test split: {test['rows']} applicants, threshold {test['threshold']:.2f}. "
        f"ROC-AUC {test['roc_auc']:.3f}, PR-AUC {test['pr_auc']:.3f}, recall(bad) {test['recall_bad']:.2f}, "
        f"precision(bad) {test['precision_bad']:.2f}, approval rate {test['approval_rate']:.2f}.",
        f"Cost per applicant {test['business_cost']:.3f}; approve everyone {trivial['approve_all']:.3f}, "
        f"reject everyone {trivial['reject_all']:.3f}.",
        "",
        "| Attribute | Group | Rows (test) | Approval rate (test, 95% CI) | Compared |",
        "|---|---|---|---|---|",
    ]
    for col, fair in report["fairness_test"].items():
        for group, row in fair["groups"].items():
            low, high = row["approval_rate_ci95"]
            lines.append(
                f"| {col} | {group} | {row['rows']} | {row['approval_rate']:.2f} ({low:.2f}-{high:.2f}) "
                f"| {'yes' if row['compared'] else 'no'} |"
            )
    return "\n".join(lines) + "\n"


def write_report(report: dict, reports_dir: Path = REPORTS_DIR) -> list[Path]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path, md_path = reports_dir / "evaluation.json", reports_dir / "evaluation.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    markdown = to_markdown(report)
    md_path.write_text(markdown, encoding="utf-8")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write(markdown)
    return [json_path, md_path]


def load_model(models_dir: Path = MODELS_DIR):
    model_path, metadata_path = models_dir / MODEL_FILE, models_dir / METADATA_FILE
    missing = [p.name for p in (model_path, metadata_path) if not p.exists()]
    if missing:
        raise EvaluationError(f"missing {', '.join(missing)} in models/: run `make pull-model` or `make train`")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    manifest_path = models_dir / "manifest.json"
    if manifest_path.exists():
        registered = json.loads(manifest_path.read_text(encoding="utf-8"))["model_version"]
        if registered != metadata["model_version"]:  # e.g. a fresh local run, not pushed yet
            print(
                f"note: evaluating {metadata['model_version']} from models/, not the registered {registered}"
                " (`make pull-model` fetches the registered one)",
                file=sys.stderr,
            )
    return joblib.load(model_path), metadata


def main() -> int:
    try:
        model, metadata = load_model()
        report = evaluate(model, metadata, load_german_credit())
    except EvaluationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for path in write_report(report):
        print(f"wrote {path.relative_to(REPORTS_DIR.parent).as_posix()}")
    print(to_markdown(report))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
