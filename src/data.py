"""Load the extended call history and cut it for a morning-before forecast.

The forecast is issued the morning before the day. Lags stay missing where the
earlier hour is absent. The weather columns are the observed conditions for
that same hour, taken from the archive, and they are part of the feature list.
Nothing in this module fills gaps or one-hot encodes categories: both would
have to be fit on the training period only.
"""

from pathlib import Path

import pandas as pd

TRAIN_END = pd.Timestamp("2025-07-01")
VALIDATION_START = pd.Timestamp("2025-01-01")
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATH = PACKAGE_ROOT / "data" / "historical_call_data_extended.xlsx"

LAG_COLUMNS = (
    "entered_same_hour_last_week",
    "entered_yesterday_same_hour",
    "entered_same_hour_4w_avg",
    "abandon_rate_yesterday",
)

CALENDAR_COLUMNS = (
    "hour",
    "day_of_week",
    "day_name",
    "month",
    "week_of_year",
    "is_weekend",
    "day_of_month",
    "days_to_month_end",
    "is_month_end",
    "is_quarter_end",
    "is_salary_window",
    "is_year_end_window",
    "is_christmas_eve",
    "is_new_years_eve",
    "is_public_holiday_zh",
    "holiday_name",
    "service_regime",
    "days_since_closure",
    "days_until_closure",
    "is_bridge_day",
    "is_school_holiday_zh",
    "school_holiday_name",
    "is_snb_decision_day",
    "is_referenzzins_change",
    "days_to_tax_deadline",
)

WEATHER_COLUMNS = (
    "temperature_c",
    "precipitation_mm",
    "snowfall_cm",
    "wind_speed_kmh",
    "is_heavy_precip",
    "is_snow",
)

# Known only once the day has started.
EXCLUDED_COLUMNS = ("abandon_rate_previous_hour",)


def morning_features():
    """Columns a model may use, including observed same-hour weather."""
    missing_flags = tuple(f"{column}_missing" for column in LAG_COLUMNS)
    return list(CALENDAR_COLUMNS + LAG_COLUMNS + missing_flags + WEATHER_COLUMNS)


def load_history(path=DEFAULT_PATH):
    """Read the extended file, drop partial days, and flag missing lags.

    The lag values themselves are left blank. `entered_same_hour_4w_avg` is the
    column already stored in the file, which skips a missing week. The baseline
    is the weekday-and-hour mean of an earlier period, built separately.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Could not find {path}. Run this from the project root.")
    calls = pd.read_excel(path)
    calls["timestamp"] = pd.to_datetime(calls["Hour"], format="%Y-%m-%d %H")
    calls = calls.sort_values("timestamp").reset_index(drop=True)
    if calls["timestamp"].duplicated().any():
        raise ValueError("Hour timestamps are not unique.")
    history = calls.loc[calls["is_partial_day"] == 0].copy()
    for column in LAG_COLUMNS:
        history[f"{column}_missing"] = history[column].isna().astype(int)
    return history.reset_index(drop=True)


def time_split(frame, cut=TRAIN_END):
    """Split on timestamp. Train is every hour before `cut`; test is the rest."""
    cut = pd.Timestamp(cut)
    train = frame.loc[frame["timestamp"] < cut].copy()
    test = frame.loc[frame["timestamp"] >= cut].copy()
    if train.empty or test.empty:
        raise ValueError(f"Cut {cut.date()} left an empty train or test set.")
    return train, test


def three_way_split(frame, validation_start=VALIDATION_START, test_start=TRAIN_END):
    """Split chronologically into model-training, validation, and outer-test data."""
    validation_start = pd.Timestamp(validation_start)
    test_start = pd.Timestamp(test_start)
    if validation_start >= test_start:
        raise ValueError("validation_start must be earlier than test_start.")

    inner_train = frame.loc[frame["timestamp"] < validation_start].copy()
    validation = frame.loc[
        frame["timestamp"].ge(validation_start) & frame["timestamp"].lt(test_start)
    ].copy()
    outer_test = frame.loc[frame["timestamp"] >= test_start].copy()
    if inner_train.empty or validation.empty or outer_test.empty:
        raise ValueError(
            "The split must leave non-empty model-training, validation, and outer-test sets."
        )
    return inner_train, validation, outer_test

CUTOFFS = [
    "2024-07-01",
    "2024-10-01",
    "2025-01-01",
    "2025-04-01",
]

def rolling_splits(frame, cutoffs=CUTOFFS, validation_months=3):
    frame = frame.sort_values("timestamp")
    
    for train_end in cutoffs:
        train_end = pd.Timestamp(train_end)
        validation_end = train_end + pd.DateOffset(months=validation_months)
        
        train = frame.loc[frame["timestamp"] < train_end].copy()
        validation = frame.loc[frame["timestamp"].ge(train_end) & frame["timestamp"].lt(validation_end)].copy()
        
        if train.empty or validation.empty:
            continue
        
        yield train_end, validation_end, train, validation
