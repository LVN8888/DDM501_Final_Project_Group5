"""Training and evaluation pipeline on synthetic rows with the German Credit schema (no download)."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HAS_ML = all(importlib.util.find_spec(name) for name in ("numpy", "pandas", "sklearn", "joblib"))
HAS_API = importlib.util.find_spec("pydantic") is not None and importlib.util.find_spec("fastapi") is not None

if HAS_ML:
    import numpy as np
    import pandas as pd

    from ml.config import Settings
    from ml.data import (
        CATEGORIES,
        NUMERIC_RANGES,
        OPENML_CATEGORIES,
        DataError,
        add_sensitive_attributes,
        correct_labels,
        validate,
    )
    from ml.evaluate import EvaluationError, evaluate, load_model, to_markdown
    from ml.features import MODEL_COLUMNS, prepare_features
    from ml.metrics import THRESHOLD_GRID, best_threshold, business_cost, group_fairness
    from ml.train import save, train

    FAST = Settings(cv_splits=3, cv_repeats=1, rf_params={"n_estimators": 40, "max_depth": 4})


def synthetic(rows=400, seed=0):
    """Random applicants with the corrected labels; default risk driven by checking_status and duration."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({col: rng.choice(levels, rows) for col, levels in CATEGORIES.items()})
    df["purpose"] = rng.choice([p for p in CATEGORIES["purpose"] if p != "education"], rows)
    for col, (low, high) in NUMERIC_RANGES.items():
        df[col] = rng.integers(low, high + 1, rows)
    risk = (
        -1.2
        + 1.2 * df["checking_status"].isin(["< 0 DM", "0-200 DM"])
        + 0.04 * (df["duration"] - 20)
        - 0.6 * (df["savings_status"] == ">= 1000 DM")
    )
    df["class"] = np.where(rng.random(rows) < 1 / (1 + np.exp(-risk)), "bad", "good")
    return df


@unittest.skipUnless(HAS_ML, "requirements-ml.txt not installed")
class DataTests(unittest.TestCase):
    def test_openml_labels_are_translated_exactly_once(self):
        openml = pd.DataFrame(
            {"checking_status": ["<0", "no checking"], "housing": ["own", "rent"], "foreign_worker": ["yes", "no"]}
        )
        corrected = correct_labels(openml)
        self.assertEqual(corrected["checking_status"].tolist(), ["no account", ">= 200 DM / salary"])
        self.assertEqual(corrected["housing"].tolist(), ["rent", "for free"])  # OpenML "own" is really "rent"
        self.assertEqual(corrected["foreign_worker"].tolist(), ["no", "yes"])
        pd.testing.assert_frame_equal(correct_labels(corrected), corrected)  # already corrected: unchanged

    def test_mixed_label_tables_are_refused(self):
        mixed = pd.DataFrame({"checking_status": ["<0", "no account"]})
        with self.assertRaisesRegex(DataError, "mixes"):
            correct_labels(mixed)

    def test_every_openml_table_has_one_level_per_corrected_level(self):
        for col, levels in OPENML_CATEGORIES.items():
            self.assertEqual(len(levels), len(CATEGORIES[col]), col)

    def test_validate_reports_unknown_levels_and_out_of_range_values(self):
        df = synthetic(50)
        validate(df)
        df.loc[0, "housing"] = "castle"
        df.loc[1, "age"] = 12
        with self.assertRaisesRegex(DataError, "housing.*castle.*age: values outside"):
            validate(df)

    def test_sex_is_unknown_for_the_mixed_personal_status_level(self):
        df = add_sensitive_attributes(synthetic(200))
        mixed = df["personal_status"] == "female non-single or male single"
        self.assertTrue((df.loc[mixed, "sex"] == "unknown").all())
        self.assertTrue(df.loc[~mixed, "sex"].isin(["male", "female"]).all())
        self.assertEqual(set(df["age_group"]), {"<25", ">=25"})


@unittest.skipUnless(HAS_ML, "requirements-ml.txt not installed")
class FeatureAndMetricTests(unittest.TestCase):
    def test_prepare_features_keeps_only_model_columns(self):
        row = synthetic(1).assign(purpose="vacation", credit_amount=1200, duration=12)
        features = prepare_features(row)
        self.assertEqual(list(features.columns), MODEL_COLUMNS)
        self.assertNotIn("personal_status", features)
        self.assertNotIn("foreign_worker", features)
        self.assertEqual(features["purpose"].iloc[0], "rare purpose")
        self.assertAlmostEqual(features["monthly_payment"].iloc[0], 100.0)
        self.assertAlmostEqual(features["log_credit_amount"].iloc[0], np.log1p(1200))

    def test_business_cost_weights_missed_defaulters_five_times(self):
        y_true, y_pred = [1, 1, 0, 0], [0, 1, 1, 0]  # one FN, one FP
        self.assertEqual(business_cost(y_true, y_pred, 5, 1), 1.5)

    def test_best_threshold_is_near_the_theoretical_one_for_calibrated_scores(self):
        rng = np.random.default_rng(1)
        proba = rng.random(20_000)
        y = (rng.random(20_000) < proba).astype(int)
        threshold = best_threshold(y, proba, 5, 1)
        self.assertIn(threshold, THRESHOLD_GRID)
        self.assertAlmostEqual(threshold, 1 / 6, delta=0.05)

    def test_group_fairness_compares_known_groups_only(self):
        y_true = np.array([0, 0, 1, 1, 0, 0, 1, 1, 0, 1])
        y_pred = np.array([0, 0, 1, 0, 1, 1, 1, 1, 0, 0])
        groups = np.array(["male"] * 4 + ["female"] * 4 + ["unknown"] * 2)
        fair = group_fairness(y_true, y_pred, groups, exclude=["unknown"])
        self.assertEqual(fair["groups"]["male"]["approval_rate"], 0.75)
        self.assertEqual(fair["groups"]["female"]["approval_rate"], 0.0)
        self.assertFalse(fair["groups"]["unknown"]["compared"])
        self.assertEqual(fair["demographic_parity_difference"], 0.75)
        self.assertEqual(fair["equalized_odds_difference"], 1.0)  # FPR 0 vs 1


@unittest.skipUnless(HAS_ML, "requirements-ml.txt not installed")
class TrainEvaluateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = synthetic()
        cls.result = train(cls.data, FAST, model_version="20261208T000000Z-abc1234")

    def test_metadata_records_the_decision_and_the_held_out_rows(self):
        meta = self.result["metadata"]
        self.assertIn(meta["decision"]["threshold"], THRESHOLD_GRID)
        self.assertEqual(meta["data"]["train_rows"] + meta["data"]["test_rows"], len(self.data))
        self.assertEqual(len(meta["data"]["test_fingerprint"]), 64)
        self.assertEqual(set(meta["cv"]["fairness"]), {"sex", "age_group"})
        self.assertEqual(meta["cv"]["n_splits"] * meta["cv"]["n_repeats"], 3)
        json.dumps(meta)  # serialisable

    @unittest.skipUnless(HAS_API, "requirements.txt not installed")
    def test_monitoring_baseline_matches_the_api_schema(self):
        from app.prediction_metrics import MonitoringBaseline

        baseline = MonitoringBaseline.model_validate(self.result["baseline"])
        self.assertEqual(baseline.model_version, "20261208T000000Z-abc1234")

    def test_model_scores_raw_rows_and_tolerates_unseen_levels(self):
        row = self.data.drop(columns="class").head(1).assign(purpose="spaceship", savings_status="gold bars")
        proba = self.result["model"].predict_proba(row)[:, 1]
        self.assertTrue(0.0 <= proba[0] <= 1.0)

    def test_evaluate_scores_the_held_out_rows_and_applies_the_gates(self):
        report = evaluate(self.result["model"], self.result["metadata"], self.data, FAST)
        self.assertEqual(report["test"]["rows"], self.result["metadata"]["data"]["test_rows"])
        self.assertEqual(len(report["gates"]), 3 + 2 * 2)
        self.assertEqual(report["passed"], all(g["passed"] for g in report["gates"]))
        self.assertIn("Model evaluation", to_markdown(report))

        strict = Settings(min_roc_auc=0.999)
        self.assertFalse(evaluate(self.result["model"], self.result["metadata"], self.data, strict)["passed"])

    def test_evaluate_refuses_different_test_rows(self):
        other = synthetic(seed=7)
        with self.assertRaisesRegex(EvaluationError, "test rows differ"):
            evaluate(self.result["model"], self.result["metadata"], other, FAST)

    def test_saved_files_load_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = save(self.result, Path(tmp))
            self.assertEqual(
                sorted(p.name for p in paths), ["metadata.json", "model.joblib", "monitoring_baseline.json"]
            )
            model, metadata = load_model(Path(tmp))
            self.assertEqual(metadata["model_version"], "20261208T000000Z-abc1234")
            row = self.data.drop(columns="class").head(3)
            np.testing.assert_allclose(model.predict_proba(row), self.result["model"].predict_proba(row))


@unittest.skipUnless(HAS_ML, "requirements-ml.txt not installed")
class NotebookWorkflowTests(unittest.TestCase):
    def test_kaggle_rows_use_notebook_features_calibration_and_holdout(self):
        from ml.feature_engineering import INPUT_COLUMNS
        from ml.model_build import build_models

        rng = np.random.default_rng(42)
        raw = pd.DataFrame({
            "Age": rng.integers(19, 65, 120),
            "Sex": rng.choice(["male", "female"], 120),
            "Job": rng.integers(0, 4, 120),
            "Housing": "own",
            "Saving accounts": rng.choice(["little", None], 120),
            "Checking account": rng.choice(["moderate", None], 120),
            "Credit amount": rng.integers(500, 5000, 120),
            "Duration": rng.integers(6, 36, 120),
            "Purpose": "radio/TV",
            "Risk": ["good", "good", "bad"] * 40,
        })
        # Exercise real nested calibration without running the full XGBoost grid in CI.
        scores = pd.DataFrame([{"model": "Logistic Regression", "roc_auc": 0.7, "roc_auc_std": 0.02}])
        with patch("ml.train.compare_models", return_value=scores), patch("ml.train.tune_xgboost") as tune:
            tune.return_value.best_score_ = 0.6
            tune.return_value.best_params_ = {}
            result = train(raw)
        meta = result["metadata"]
        self.assertEqual(meta["features"]["input_columns"], list(INPUT_COLUMNS))
        self.assertEqual(len(INPUT_COLUMNS), 7)
        self.assertEqual(meta["data"]["train_rows"], 108)
        self.assertEqual(meta["model"]["calibration"], "sigmoid")
        self.assertEqual(set(build_models()), {"Logistic Regression", "Random Forest", "XGBoost"})
        self.assertIn("unknown", meta["features"]["categories"]["saving_accounts"])
        report = evaluate(result["model"], meta, raw)
        self.assertEqual(report["holdout"]["calibrated"]["rows"], 12)
        self.assertEqual(report["threshold"], meta["decision"]["threshold"])
        self.assertEqual(len(report["gates"]), 7)
        with tempfile.TemporaryDirectory() as tmp:
            save(result, Path(tmp))
            model, loaded = load_model(Path(tmp))
            self.assertEqual(loaded["features"], meta["features"])
            with self.assertRaisesRegex(EvaluationError, "test rows differ"):
                evaluate(model, loaded, raw.assign(Duration=50))


if __name__ == "__main__":
    unittest.main()
