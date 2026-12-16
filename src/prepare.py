"""Training-time preparation for the morning-before feature list.

The transformer is built here and fit later, on the training rows only. Fitting
it on the whole history would let the test period into the medians and the
category list.
"""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def column_groups(frame, features):
    """Split features into numeric columns and string columns."""
    categorical = [column for column in features if frame[column].dtype == object]
    numeric = [column for column in features if column not in categorical]
    return numeric, categorical


def make_preprocessor(frame, features, scale_numeric=False):
    """Median-fill numeric columns and one-hot encode string columns.

    Blank lags are the numeric columns that are missing. The median is not
    computed in this function. It is computed when the returned transformer
    is fit. String columns are `day_name`, `holiday_name`, `school_holiday_name`,
    and `service_regime`. A category absent from the fit is ignored.
    """
    numeric, categorical = column_groups(frame, features)
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    return ColumnTransformer(
        [
            ("numeric", Pipeline(numeric_steps), numeric),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical,
            ),
        ]
    )
