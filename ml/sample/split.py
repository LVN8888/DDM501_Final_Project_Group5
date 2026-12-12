"""Create the sample's stratified holdout and training folds."""

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from ml.sample.data_cleaning import TARGET

SEED = 42
FOLDS = 5


def split_data(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train, test = train_test_split(data, test_size=0.1, random_state=SEED, stratify=data[TARGET])
    smallest_class = int(train[TARGET].value_counts().min())
    largest_validation_fold = (smallest_class + FOLDS - 1) // FOLDS
    if smallest_class - largest_validation_fold < FOLDS or test[TARGET].nunique() != 2:
        raise ValueError("The split needs both risk classes in the holdout and in each calibration fold.")
    return train, test


def validation_folds() -> StratifiedKFold:
    return StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
