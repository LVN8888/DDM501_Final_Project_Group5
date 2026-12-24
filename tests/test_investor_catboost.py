"""Regression checks for the fixed CatBoost comparison in the Investor runner."""

import tests.requires_ml  # noqa: F401  (skips this module when requirements-ml.txt is missing)

# isort: split
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import TimeSeriesSplit
from threadpoolctl import threadpool_limits

from ml.investor.config import DATE, LOAN_INPUTS, LOAN_TARGET
from ml.investor.model_build import CATBOOST, catboost_candidate
from ml.investor.review import REVIEW_POLICY, run_review
from ml.investor.run import main, run
from ml.investor.split import prepare_loans, split_loans
from ml.investor.tuning import calibrate


def loans():
    rng = np.random.default_rng(42)
    size = 720
    grade = rng.integers(0, 4, size)
    return pd.DataFrame(
        {
            "loan_issued_at": pd.date_range("2023-10-01", periods=size),
            "issued_amount": rng.integers(500, 5000, size),
            "initial_loan_duration": rng.choice([12, 24, 36], size),
            "initial_interest_rate": rng.uniform(0.05, 0.2, size),
            "combined_income": rng.choice([1000.0, 2000.0, 3000.0, np.nan], size),
            "country": rng.choice(["Finland", "Estonia"], size),
            "customer_risk_rating": np.array(["AA", "B", "C", "G"])[grade],
            LOAN_TARGET: (rng.random(size) < 0.04 + 0.12 * grade).astype(float),
        }
    )


class InvestorTests(unittest.TestCase):
    def test_review_cli_uses_rolling_bundle_and_ranks_exact_batch_quota(self):
        raw = loans().iloc[:27].drop(columns=LOAN_TARGET).assign(loan_id=[f"{i:04}" for i in range(27)])
        scores = np.zeros(len(raw))
        scores[[5, 9, 11]] = 0.9
        model = Mock()
        model.predict_proba.return_value = np.column_stack([1 - scores, scores])
        metadata = {"selection_policy": REVIEW_POLICY, "features": LOAN_INPUTS}

        with tempfile.TemporaryDirectory() as directory, patch(
            "ml.investor.review.load_model", return_value=(model, metadata)
        ) as load:
            output = Path(directory)
            source = output / "unlabeled.csv"
            model_dir = output / "selected"
            raw.to_csv(source, index=False)
            args = ["ml.investor.run", "--review-batch", str(source), "--review-model-dir", str(model_dir)]
            with patch("sys.argv", [*args, "--output", directory]):
                main()

            load.assert_called_once_with(model_dir)
            model.predict_proba.assert_called_once()
            self.assertEqual(list(model.predict_proba.call_args.args[0]), LOAN_INPUTS)
            queue = pd.read_csv(output / "review_queue.csv", dtype={"loan_id": "string"})
            self.assertEqual(queue.review_rank.tolist(), [1, 2])
            self.assertEqual(queue.input_row.tolist(), [7, 11])
            self.assertEqual(queue.loan_id.tolist(), ["0005", "0009"])
            np.testing.assert_allclose(queue.pd12, [0.9, 0.9])

            raw.iloc[:9].to_csv(source, index=False)
            model.predict_proba.return_value = np.column_stack([1 - scores[:9], scores[:9]])
            target, count, reviewed = run_review(source, output, model_dir)
            self.assertEqual((count, reviewed), (9, 0))
            self.assertTrue(pd.read_csv(target).empty)

    def test_review_rejects_full_fit_and_preserves_existing_queue(self):
        with tempfile.TemporaryDirectory() as directory, patch(
            "ml.investor.review.load_model", return_value=(Mock(), {"selection_policy": "full_mature_refit"})
        ):
            output = Path(directory)
            source = output / "batch.csv"
            queue = output / "review_queue.csv"
            loans().iloc[:10].drop(columns=LOAN_TARGET).to_csv(source, index=False)
            queue.write_text("existing\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "24-month PD12 bundle"):
                run_review(source, output)
            self.assertEqual(queue.read_text(encoding="utf-8"), "existing\n")

    def test_backtest_cli_fits_mature_labels_and_reports_recall_at_fixed_capacity(self):
        raw = loans()
        train, _ = split_loans(prepare_loans(raw))

        def increasing_scores(features):
            scores = np.arange(len(features)) / len(features)
            return np.column_stack([1 - scores, scores])

        with (
            tempfile.TemporaryDirectory() as directory,
            patch("ml.investor.run.load_loans", return_value=raw),
            patch("ml.investor.backtest.catboost_candidate") as candidate,
        ):
            workbook = Path(directory) / "loans.xlsx"
            workbook.touch()
            model = candidate.return_value
            model.fit.return_value = model
            model.predict_proba.side_effect = increasing_scores
            argv = ["ml.investor.run", "--workbook", str(workbook), "--output", directory, "--backtest"]
            with patch("sys.argv", argv):
                main()

            folds = pd.read_csv(Path(directory) / "backtest_folds.csv")
            summary = pd.read_csv(Path(directory) / "backtest_summary.csv").set_index("review_pct")
            self.assertEqual(folds.status.tolist(), ["no_mature_train_rows"] * 3 + ["scored"] * 2)
            self.assertEqual(model.fit.call_count, 2)
            self.assertEqual(summary.index.tolist(), [5, 10, 20])

            for row, fit, predict in zip(
                folds.iloc[3:].itertuples(), model.fit.call_args_list, model.predict_proba.call_args_list, strict=True
            ):
                train_features = fit.args[0]
                validation = predict.args[0]
                start = validation[DATE].min()
                cutoff = start - pd.DateOffset(months=12)
                pd.testing.assert_frame_equal(train_features, train.loc[train[DATE].le(cutoff), LOAN_INPUTS])
                self.assertEqual(train_features[DATE].max(), cutoff)
                actual = train.loc[validation.index, "risk"]
                expected_ap = average_precision_score(actual, increasing_scores(validation)[:, 1])
                self.assertAlmostEqual(row.average_precision, expected_ap)
                for pct in summary.index:
                    reviewed = len(validation) * pct // 100
                    caught = actual.iloc[-reviewed:].sum()
                    self.assertEqual(getattr(row, f"reviewed_at_{pct}_pct"), reviewed)
                    self.assertAlmostEqual(getattr(row, f"recall_at_{pct}_pct"), caught / actual.sum())

            for pct, row in summary.iterrows():
                self.assertAlmostEqual(row.mean_average_precision, folds.average_precision.mean())
                self.assertEqual(row.defaults_caught, folds[f"defaults_caught_at_{pct}_pct"].sum())
                self.assertAlmostEqual(row.recall, row.defaults_caught / row.validation_defaults)

    def test_run_exports_fixed_catboost_and_logistic_on_same_holdout(self):
        raw = loans()
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("ml.investor.run.load_loans", return_value=raw),
            threadpool_limits(1),
        ):
            output = Path(directory) / "out"
            report = run(output=output, trials=1)
            self.assertEqual(report["selected_model"], CATBOOST)
            self.assertEqual(report["selection_policy"], "configured_primary_model")
            _, holdout = split_loans(prepare_loans(raw))
            table = pd.read_csv(output / "catboost_vs_logistic.csv")
            overall = table[table.scope == "all"].set_index("model")
            self.assertEqual(overall.loc[CATBOOST, "probability_method"], "raw")
            self.assertEqual(overall.loc["Logistic", "probability_method"], "sigmoid")
            self.assertTrue(overall.rows.eq(len(holdout)).all())
            self.assertTrue(overall.defaults.eq(holdout.risk.sum()).all())
            grade_g = table[table.scope == "G"]
            self.assertEqual(len(grade_g), 2)
            self.assertTrue(grade_g.rows.eq(holdout.customer_risk_rating.eq("G").sum()).all())
            np.testing.assert_array_equal(table.review_cost, 5 * table.false_negatives + table.false_positives)
            self.assertTrue((output / "figures" / "catboost_vs_logistic.png").is_file())
            cross_validation = pd.read_csv(output / "model_comparison.csv")
            self.assertEqual(cross_validation.Model.str.startswith(CATBOOST).sum(), 1)
            self.assertTrue(cross_validation.loc[cross_validation.Model.eq(CATBOOST), "selected"].item())
            self.assertEqual(cross_validation.selected.sum(), 1)
            self.assertTrue(cross_validation.selection_policy.eq("configured_primary_model").all())
            bundle = joblib.load(output / "investor_credit_risk.joblib")
            self.assertEqual(bundle["name"], CATBOOST)
            self.assertEqual(bundle["selection_policy"], "configured_primary_model")
            scores = bundle["model"].predict_proba(holdout[LOAN_INPUTS])[:, 1]
            self.assertAlmostEqual(scores.mean(), report["predicted"])
            self.assertEqual(report["probability_method"], bundle["probability_method"])
            with ZipFile(output.with_suffix(".zip")) as archive:
                self.assertIn("catboost_vs_logistic.csv", archive.namelist())
                self.assertIn("ml/investor/feature_engineering.py", archive.namelist())

    def test_catboost_candidate_uses_native_categories_and_raw_pd(self):
        train, holdout = split_loans(prepare_loans(loans()))
        X, y = train[LOAN_INPUTS], train["risk"].to_numpy()
        folds = list(TimeSeriesSplit(n_splits=5).split(X))
        with threadpool_limits(1):
            original, scoring, _, threshold, costs = calibrate(catboost_candidate(), X, y, folds, use_sigmoid=False)
        self.assertIs(scoring, original)
        model = original.steps[-1][1]
        self.assertEqual(model.tree_count_, 300)
        self.assertEqual(model.get_cat_feature_indices(), [8, 9])
        self.assertEqual(threshold, costs.iloc[0].threshold)
        self.assertTrue(np.isfinite(scoring.predict_proba(holdout[LOAN_INPUTS])).all())


if __name__ == "__main__":
    unittest.main()
