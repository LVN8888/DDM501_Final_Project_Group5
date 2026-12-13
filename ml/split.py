"""Create the sample's stratified holdout and training folds."""

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from ml.data_cleaning import TARGET

TEST_SIZE = 0.1
SEED = 42
FOLDS = 5
SMOTE_NEIGHBORS = 5


def split_data(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train, test = train_test_split(data, test_size=TEST_SIZE, random_state=SEED, stratify=data[TARGET])
    smallest_class = int(train[TARGET].value_counts().min())
    # Out-of-fold predictions nest calibration folds inside validation folds.
    for _ in range(2):
        smallest_class -= (smallest_class + FOLDS - 1) // FOLDS
    if smallest_class <= SMOTE_NEIGHBORS or test[TARGET].nunique() != 2:
        raise ValueError("Need both holdout classes and at least six rows per class in each SMOTENC fit.")
    return train, test


def validation_folds() -> StratifiedKFold:
    return StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
