"""Fit sigmoid calibration and get out-of-fold calibrated training probabilities."""

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import Pipeline

from ml.sample.split import validation_folds


def calibrate_model(
    selected: Pipeline, X: pd.DataFrame, y: pd.Series, jobs: int
) -> tuple[CalibratedClassifierCV, np.ndarray]:
    calibrated = CalibratedClassifierCV(estimator=selected, method="sigmoid", cv=validation_folds())
    probabilities = cross_val_predict(calibrated, X, y, cv=validation_folds(), method="predict_proba", n_jobs=jobs)[
        :, 1
    ]
    return calibrated.fit(X, y), probabilities
