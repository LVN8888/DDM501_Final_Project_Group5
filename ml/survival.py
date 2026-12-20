"""Survival challenger: a model that also learns from loans younger than 12 months.

python -m ml.survival [--workbook PATH] [--output DIR] [--register]

The logistic model of ``ml.run`` learns only from loans whose 12 months have passed, so its newest outcome is a
year old. This model follows every loan month by month up to the day it is trained, with two exits: default and
full repayment. A loan still running on that day counts for the months it has run. Its 12-month default
probability adds, month by month, the chance of still running times the chance of defaulting in that month.
Evidence: experiments/survival_backtest.md (+0.007 AP over the 12-month-gap logistic model, current features).

Data: the workbook, read locally, never uploaded. Six outcome columns (below) only build each loan's exit and its
day; they are dropped before the model sees the loan. Loans without a 12-month outcome are kept: they are what
this model adds.

Evaluation, all on the holdout of ``ml.split`` (the newest 20% of labeled loans), as of its first day T:
  survival               every loan issued before T, followed up to T
  logistic, 12-month gap the C + D logistic model on loans issued 12 months before T (what a live model has)
  logistic, no gap       the same on every labeled loan before T, with outcomes only known after T (reference)
Each model's cost threshold (3 x missed defaults + false alarms) is chosen the same way on the last validation block of
the training loans. The bundle's model is refitted on every loan up to the snapshot, so it has seen the
holdout loans: it is promoted by hand from this evaluation, not by the retraining gate.

Aggregate tables and the bundle go to reports/survival_results/. With MLFLOW_TRACKING_URI set, one run is logged
in the investor-credit-risk experiment (tag model_family=survival); --register also registers the model.
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

from app.rules import load_rule_set
from ml.config import COST_RATIO, DATE, GAP_MONTHS, LOAN_INPUTS, LOAN_TARGET, ROOT, SEED, START, WORKBOOK
from ml.data import load_loans
from ml.data_cleaning import country_counts
from ml.export import monitoring_baseline, serving_levels
from ml.feature_engineering import candidate
from ml.policy import eur_result
from ml.split import prepare_loans, split_loans

OUTPUT = ROOT / "reports" / "survival_results"
BUNDLE = "investor_credit_risk.joblib"
NAME = "Survival logistic"
OUTCOME_COLUMNS = [
    "debt_occured_date_local",  # first missed payment
    "months_in_default",
    "is_default",
    "early_repaid_at",
    "loan_last_recorded_action_date_local",
    "loan_status",
]
RUNNING, DEFAULT, REPAID = 0, 1, 2
MONTH = 30.44  # days
HORIZON = 12  # months
DEFAULT_LAG_DAYS = 90  # a default is declared about 90 days after the first missed payment
CONTINUE_SAMPLE = 0.25  # share of "still running" loan-months kept; each kept one weighs 1 / CONTINUE_SAMPLE
GRID = np.arange(0, 101) / 100
BOOTSTRAPS = 1000


def to_date(values):
    """Dates that the export stores either as dates or as Excel serial numbers (docs/data-issues.md, issue 13)."""
    if pd.api.types.is_datetime64_any_dtype(values):
        return values
    serial = pd.to_numeric(values, errors="coerce")
    parsed = pd.to_datetime(values.where(serial.isna()), errors="coerce")
    return parsed.fillna(pd.to_datetime(serial, unit="D", origin="1899-12-30"))


def survival_loans(raw, snapshot=None):
    """Every loan issued from START, labeled or not, with its exit (event) and the day of it (event_day).

    Returns the loans (excel_row, the model inputs, risk, event, event_day) and the snapshot date. The outcome
    columns are dropped here, so no model can read them.
    """
    df = raw.reset_index(drop=True).copy()
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_", regex=False)
    if absent := set([*LOAN_INPUTS, LOAN_TARGET, *OUTCOME_COLUMNS]).difference(df.columns):
        raise ValueError(f"Missing fields for the survival model: {sorted(absent)}")
    if "excel_row" not in df.columns:
        # As ml.data.select_fields: exact repeats dropped, workbook row numbers kept.
        df = df.loc[~df.duplicated()]
        df.insert(0, "excel_row", df.index + 2)
    df[DATE] = to_date(df[DATE])
    df["loan_last_recorded_action_date_local"] = to_date(df["loan_last_recorded_action_date_local"])
    if snapshot is None:
        snapshot = max(df["loan_last_recorded_action_date_local"].max(), df[DATE].max())
    snapshot = pd.Timestamp(snapshot)
    df = df.loc[df[DATE] >= START].reset_index(drop=True)
    label = pd.to_numeric(df[LOAN_TARGET], errors="coerce")

    # Default: first missed payment + 90 days, else the declaration implied by months in default. It counts for a
    # loan labeled 1 (which defaulted within 12 months by definition) and an unlabeled loan in default now.
    defaulted = pd.to_numeric(df["is_default"], errors="coerce").eq(1)
    months_in_default = pd.to_numeric(df["months_in_default"], errors="coerce")
    declared = snapshot - pd.to_timedelta(months_in_default * MONTH, unit="D")
    debt = to_date(df["debt_occured_date_local"])
    day = (debt + pd.Timedelta(days=DEFAULT_LAG_DAYS) - df[DATE]).dt.days
    day = day.fillna((declared - df[DATE]).dt.days.where(defaulted))
    has_default = label.eq(1) | (label.isna() & defaulted)
    known = day.where(label.eq(1) & day.between(1, 365))  # complete histories only
    fill = known.median() if known.notna().any() else 180
    default_day = day.where(day.between(1, 365), fill).clip(1, 365).where(has_default)

    # Full repayment: the early repayment date, else the last recorded action of a repaid loan.
    last_action = df["loan_last_recorded_action_date_local"]
    repaid = to_date(df["early_repaid_at"]).fillna(last_action.where(df["loan_status"].eq("Repaid")))
    repaid_day = (repaid - df[DATE]).dt.days.clip(lower=0)
    repaid_day = repaid_day.where(~has_default & (repaid_day <= 365))

    event = np.select([default_day.notna(), repaid_day.notna()], [DEFAULT, REPAID], RUNNING)
    loans = df[["excel_row", *LOAN_INPUTS]].assign(
        risk=label, event=event, event_day=default_day.fillna(repaid_day).to_numpy()
    )
    return loans.sort_values([DATE, "excel_row"], ignore_index=True), snapshot


def follow_up(loans, cutoff):
    """What was known on ``cutoff``: loans issued before it, months followed (rows) and the exit seen (exit)."""
    cutoff = pd.Timestamp(cutoff)
    part = loans.loc[loans[DATE] < cutoff].reset_index(drop=True)
    age = (cutoff - part[DATE]).dt.days.to_numpy()
    day = part.event_day.to_numpy(dtype=float)
    seen = (part.event.to_numpy() != RUNNING) & (day < age)
    rows = np.where(seen, np.ceil(np.maximum(np.nan_to_num(day), 1) / MONTH), np.floor(age / MONTH))
    rows = np.clip(rows, 0, HORIZON).astype(int)
    exits = np.where(seen, part.event.to_numpy(), RUNNING)
    return part, rows, exits


class SurvivalModel(BaseEstimator):
    """Monthly exits (running, default, repaid) by a multinomial logistic regression on the C + D features plus
    the month of age. ``predict_proba`` returns the 12-month default probability like any classifier."""

    def __init__(self, sample=CONTINUE_SAMPLE, random_state=SEED):
        self.sample = sample
        self.random_state = random_state

    def fit(self, X, rows, exits):
        rows, exits = np.asarray(rows), np.asarray(exits)
        keep = rows > 0
        self.prepare_ = candidate(LogisticRegression())[:-1]  # the features of ml.run's candidates
        features = self.prepare_.fit_transform(X.loc[keep], np.zeros(int(keep.sum())))
        rows, exits = rows[keep], exits[keep]
        loan = np.repeat(np.arange(len(rows)), rows)
        month = np.concatenate([np.arange(1, n + 1) for n in rows])
        outcome = np.where(month == np.repeat(rows, rows), np.repeat(exits, rows), RUNNING)
        rng = np.random.default_rng(self.random_state)
        sampled = (outcome != RUNNING) | (rng.random(len(outcome)) < self.sample)
        weight = np.where(outcome != RUNNING, 1.0, 1 / self.sample)[sampled]
        design = np.hstack([features[loan[sampled]], np.eye(HORIZON)[month[sampled] - 1]])
        self.model_ = LogisticRegression(max_iter=2000, random_state=self.random_state)
        self.model_.fit(design, outcome[sampled], sample_weight=weight)
        self.loan_months_ = int(len(outcome))
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        features = self.prepare_.transform(X)
        classes = list(self.model_.classes_)
        running, default = np.ones(len(features)), np.zeros(len(features))
        for month in range(HORIZON):
            age = np.zeros((len(features), HORIZON))
            age[:, month] = 1
            hazard = self.model_.predict_proba(np.hstack([features, age]))
            p_default = hazard[:, classes.index(DEFAULT)] if DEFAULT in classes else 0.0
            default += running * p_default
            running *= hazard[:, classes.index(RUNNING)]
        default = np.clip(default, 0, 1)
        return np.column_stack([1 - default, default])


def fit_as_of(loans, cutoff):
    part, rows, exits = follow_up(loans, cutoff)
    return SurvivalModel().fit(part[LOAN_INPUTS], rows, exits), part, rows, exits


def cost_threshold(y, prob):
    """The 0.01 grid cutoff with the lowest COST_RATIO x missed defaults + false alarms (as ml.tuning)."""
    costs = []
    for t in GRID:
        _, fp, fn, _ = confusion_matrix(y, (prob >= t).astype(int), labels=[0, 1]).ravel()
        costs.append(COST_RATIO * fn + fp)
    return float(GRID[int(np.argmin(costs))])


def scores(name, y, prob, threshold, train_loans, train_to):
    tn, fp, fn, tp = confusion_matrix(y, (prob >= threshold).astype(int), labels=[0, 1]).ravel()
    return dict(
        model=name,
        train_loans=int(train_loans),
        train_to=str(pd.Timestamp(train_to).date()),
        ap=average_precision_score(y, prob),
        auc=roc_auc_score(y, prob),
        brier=brier_score_loss(y, prob),
        mean_prediction=float(prob.mean()),
        default_rate=float(y.mean()),
        cost_threshold=threshold,
        flagged=int(tp + fp),
        false_negatives=int(fn),
        false_positives=int(fp),
        cost=int(COST_RATIO * fn + fp),
        eur=eur_result(tn, fn),
    )


def ap_interval(y, a, b, rng):
    """Paired bootstrap of AP(b) - AP(a): mean and 95% interval."""
    diffs = []
    for _ in range(BOOTSTRAPS):
        i = rng.integers(0, len(y), len(y))
        diffs.append(average_precision_score(y[i], b[i]) - average_precision_score(y[i], a[i]))
    return float(np.mean(diffs)), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def logistic(train):
    pipe = candidate(LogisticRegression(max_iter=1000, random_state=SEED))
    return pipe.fit(train[LOAN_INPUTS], train["risk"].to_numpy())


def evaluate_survival(raw, snapshot=None):
    """Survival against the logistic model on the ml holdout, as of its first day. Returns tables and figures."""
    loans, snapshot = survival_loans(raw, snapshot)
    train, holdout = split_loans(prepare_loans(raw))
    T = holdout[DATE].min()
    y_hold = holdout["risk"].to_numpy()

    def fit_three(cutoff, labeled):
        """The three models as of ``cutoff``: survival, logistic with the 12-month gap, logistic without."""
        gap = labeled.loc[labeled[DATE] < cutoff - pd.DateOffset(months=GAP_MONTHS)]
        if gap["risk"].nunique() < 2:
            raise ValueError(f"The 12-month gap model needs both outcomes among loans issued a year before {cutoff}")
        survival, part, rows, exits = fit_as_of(loans, cutoff)
        models = {"survival": survival, "logistic, 12-month gap": logistic(gap), "logistic, no gap": logistic(labeled)}
        return (
            models,
            dict(
                survival=(len(part), cutoff),
                gap=(len(gap), cutoff - pd.DateOffset(months=GAP_MONTHS)),
                none=(len(labeled), cutoff),
            ),
            (part, exits, survival),
        )

    # Thresholds: the last validation block of the training loans, as in ml.tuning (TimeSeriesSplit, 5 folds),
    # each model fitted as of the block's first day.
    _, validation = list(TimeSeriesSplit(n_splits=5).split(train))[-1]
    block, before = train.iloc[validation], train.iloc[: validation[0]]
    val_models, *_ = fit_three(block[DATE].min(), before)
    thresholds = {
        name: cost_threshold(block["risk"].to_numpy(), m.predict_proba(block[LOAN_INPUTS])[:, 1])
        for name, m in val_models.items()
    }
    threshold = thresholds["survival"]
    print(f"Cost thresholds {thresholds} (validation from {block[DATE].min().date()})")

    models, sizes_of, (part, exits, model) = fit_three(T, train)
    prob = {name: m.predict_proba(holdout[LOAN_INPUTS])[:, 1] for name, m in models.items()}

    young = (T - part[DATE]).dt.days < 365
    sizes = dict(
        as_of=str(T.date()),
        loans_followed=len(part),
        loan_months=model.loan_months_,
        defaults_seen=int((exits == DEFAULT).sum()),
        repaid_seen=int((exits == REPAID).sum()),
        younger_than_12_months=int(young.sum()),
        defaults_seen_among_them=int((young & (exits == DEFAULT)).sum()),
        still_running_among_them=int((young & (exits == RUNNING)).sum()),
    )
    evaluation = pd.DataFrame(
        [
            scores(name, y_hold, prob[name], thresholds[name], *sizes_of[key])
            for name, key in [("survival", "survival"), ("logistic, 12-month gap", "gap"), ("logistic, no gap", "none")]
        ]
    )
    rng = np.random.default_rng(SEED)
    bootstrap = pd.DataFrame(
        [
            [
                "survival vs logistic, 12-month gap",
                *ap_interval(y_hold, prob["logistic, 12-month gap"], prob["survival"], rng),
            ],
            ["survival vs logistic, no gap", *ap_interval(y_hold, prob["logistic, no gap"], prob["survival"], rng)],
        ],
        columns=["comparison", "ap_difference", "ap_low", "ap_high"],
    )
    month = holdout[DATE].dt.to_period("M").astype(str).to_numpy()
    monthly = pd.DataFrame(
        [
            {
                "month": m,
                "loans": int((month == m).sum()),
                "default_rate": float(y_hold[month == m].mean()),
                **{name: average_precision_score(y_hold[month == m], p[month == m]) for name, p in prob.items()},
            }
            for m in sorted(set(month))
            if len(set(y_hold[month == m])) == 2
        ]
    )
    return dict(
        loans=loans,
        snapshot=snapshot,
        holdout=holdout,
        threshold=threshold,
        survival_prob=prob["survival"],
        tables=dict(
            survival_evaluation=evaluation,
            survival_bootstrap=bootstrap,
            survival_monthly=monthly,
            survival_follow_up=pd.DataFrame([sizes]),
        ),
    )


def train_bundle(result, output):
    """Refit on every loan up to the snapshot and write a bundle the API serves like ml.export's."""
    loans, snapshot = result["loans"], result["snapshot"]
    final, part, *_ = fit_as_of(loans, snapshot + pd.Timedelta(days=1))
    rules = load_rule_set()
    evaluation = result["tables"]["survival_evaluation"].set_index("model")
    bundle = dict(
        model=final,
        rule_set=rules.model_dump(),
        threshold=result["threshold"],
        cost_threshold=result["threshold"],
        reference_ap=float(evaluation.loc["survival", "ap"]),
        features=LOAN_INPUTS,
        target=LOAN_TARGET,
        name=NAME,
        levels=serving_levels(part[LOAN_INPUTS]),
        country_loans=country_counts(part[LOAN_INPUTS]),
        monitoring=monitoring_baseline(part[LOAN_INPUTS], result["survival_prob"], result["threshold"]),
        survival=dict(
            snapshot=str(snapshot.date()),
            evaluated_as_of=str(result["holdout"][DATE].min().date()),
            horizon_months=HORIZON,
            default_lag_days=DEFAULT_LAG_DAYS,
            loans=len(part),
            loan_months=final.loan_months_,
        ),
    )
    path = Path(output) / BUNDLE
    joblib.dump(bundle, path)
    sample = result["holdout"][LOAN_INPUTS].head()
    np.testing.assert_allclose(joblib.load(path)["model"].predict_proba(sample), final.predict_proba(sample))
    return bundle


def log_run(output, result, bundle, workbook, register):
    import mlflow
    import mlflow.sklearn

    from ml import tracking

    evaluation = result["tables"]["survival_evaluation"].set_index("model")
    bootstrap = result["tables"]["survival_bootstrap"].set_index("comparison")
    commit = tracking.git_commit()
    mlflow.set_experiment(tracking.EXPERIMENT)
    with mlflow.start_run(run_name=f"survival {commit[:7]}") as run:
        mlflow.set_tags({"model_family": "survival", "selected_model": NAME, "git_commit": commit, "trigger": "manual"})
        mlflow.log_params(
            {
                "seed": SEED,
                "start": START.date().isoformat(),
                "snapshot": bundle["survival"]["snapshot"],
                "evaluated_as_of": bundle["survival"]["evaluated_as_of"],
                "cost_ratio": COST_RATIO,
                "workbook": Path(workbook).name,
                "workbook_sha256": tracking.file_sha256(workbook),
            }
        )
        survival = evaluation.loc["survival"]
        gap = bootstrap.loc["survival vs logistic, 12-month gap"]
        mlflow.log_metrics(
            {
                **{f"holdout_{key}": float(survival[key]) for key in ("ap", "auc", "brier", "cost", "eur")},
                "cost_threshold": float(result["threshold"]),
                "logistic_gap_ap": float(evaluation.loc["logistic, 12-month gap", "ap"]),
                "ap_vs_logistic_gap": float(gap.ap_difference),
                "ap_vs_logistic_gap_low": float(gap.ap_low),
                "ap_vs_logistic_gap_high": float(gap.ap_high),
            }
        )
        for name in result["tables"]:
            mlflow.log_artifact(str(Path(output) / f"{name}.csv"))
        mlflow.sklearn.log_model(
            bundle["model"],
            name="model",
            registered_model_name=tracking.REGISTERED_MODEL if register else None,
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
            code_paths=[str(Path(__file__).parent)],
        )
        return run.info.run_id


def run(workbook=WORKBOOK, output=OUTPUT, snapshot=None, register=False):
    from ml import tracking

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    raw = pd.read_pickle(workbook) if Path(workbook).suffix == ".pkl" else load_loans(workbook)
    result = evaluate_survival(raw, snapshot)
    del raw
    for name, table in result["tables"].items():
        table.to_csv(output / f"{name}.csv", index=False)
        print(table.round(4).to_string())
    bundle = train_bundle(result, output)
    if tracking.enabled():
        bundle["mlflow_run_id"] = log_run(output, result, bundle, workbook, register)
    return result, bundle


def main():
    import matplotlib.pyplot as plt

    from ml import tracking

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workbook", type=Path, default=WORKBOOK, help=".xlsx, .parquet or a pickled DataFrame")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--snapshot", help="date of the export (default: its latest recorded action)")
    parser.add_argument("--register", action="store_true", help="register the model in MLflow (not by default)")
    args = parser.parse_args()
    plt.switch_backend("Agg")
    tracking.load_env_file(ROOT / ".env")
    result, bundle = run(args.workbook, args.output, args.snapshot, args.register)
    print(f"Survival bundle in {args.output / BUNDLE}, cost threshold {bundle['cost_threshold']:.2f}")


if __name__ == "__main__":
    main()
