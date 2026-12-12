"""Scale and impute numerical features, and one-hot encode categories."""

from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml.sample.feature_engineering import CATEGORICAL_FEATURES, INDICATORS, NUMERIC_FEATURES

SMOTE_CATEGORIES = [*CATEGORICAL_FEATURES, *INDICATORS]


def build_preprocessor() -> ColumnTransformer:
    numerical = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("imputer", KNNImputer(n_neighbors=5)),
        ]
    )
    # Preserve column names and discrete values for SMOTENC.
    return ColumnTransformer(
        [
            ("num", numerical, list(NUMERIC_FEATURES)),
            ("cat", SimpleImputer(strategy="constant", fill_value="unknown"), list(CATEGORICAL_FEATURES)),
            ("flags", "passthrough", list(INDICATORS)),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


def build_encoder() -> ColumnTransformer:
    return ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), SMOTE_CATEGORIES)],
        remainder="passthrough",
    )
