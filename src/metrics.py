"""Scores for hourly call-demand forecasts.

WAPE selects a model. MAE is the same error in calls per hour. RMSE is the
tie-break. Shortfall and surplus split WAPE by direction and are reported,
not used to select. aggregate_scores adds the hours up to half-days or days
before scoring, which is closer to how staff are rostered.
"""

import numpy as np
import pandas as pd

SLICE_ORDER = ("weekday", "weekend", "holiday_reduced")
# Hours before this clock hour are the morning half-day, the rest the afternoon.
# Change it to match the real shift change once it is known.
HALF_DAY_SPLIT_HOUR = 13


def scores(actual, forecast):
    """Score a forecast against hourly call counts.

    Rows where either series is missing or not finite are left out. Shortfall
    is calls that arrived above the forecast, divided by total calls. Surplus
    is forecast calls that never came, divided by total calls. The two add up
    to WAPE.
    """
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    if actual.shape != forecast.shape:
        raise ValueError("actual and forecast must have the same shape")
    keep = np.isfinite(actual) & np.isfinite(forecast)
    actual = actual[keep]
    forecast = forecast[keep]
    if len(actual) == 0:
        return pd.Series(
            {
                "hours": 0,
                "mean_calls": np.nan,
                "mae": np.nan,
                "rmse": np.nan,
                "medae": np.nan,
                "wape": np.nan,
                "shortfall": np.nan,
                "surplus": np.nan,
                "mape": np.nan,
                "smape": np.nan,
                "r2": np.nan,
                "bias": np.nan,
            }
        )

    absolute_error = np.abs(actual - forecast)
    percentage_base = np.abs(actual) + np.abs(forecast)
    percentage_error = np.divide(
        absolute_error, actual, out=np.full_like(absolute_error, np.nan), where=actual > 0
    )
    symmetric_error = np.divide(
        2 * absolute_error,
        percentage_base,
        out=np.full_like(absolute_error, np.nan),
        where=percentage_base > 0,
    )
    residual_sum = np.sum((actual - forecast) ** 2)
    total_sum = np.sum((actual - actual.mean()) ** 2)
    total_calls = actual.sum()
    return pd.Series(
        {
            "hours": len(actual),
            "mean_calls": actual.mean(),
            "mae": absolute_error.mean(),
            "rmse": np.sqrt(np.mean((actual - forecast) ** 2)),
            "medae": np.median(absolute_error),
            "wape": absolute_error.sum() / total_calls,
            "shortfall": np.maximum(actual - forecast, 0).sum() / total_calls,
            "surplus": np.maximum(forecast - actual, 0).sum() / total_calls,
            "mape": np.nanmean(percentage_error),
            "smape": np.nanmean(symmetric_error),
            "r2": 1 - residual_sum / total_sum,
            "bias": np.mean(forecast - actual),
        }
    )


def aggregate_scores(frame, actual, forecast, by="day", split_hour=HALF_DAY_SPLIT_HOUR):
    """Score a forecast after adding hours up to days or half-days.

    `frame` must contain `timestamp` and be aligned with `actual` and
    `forecast`. `by` is "day" or "halfday"; a half-day splits each date at
    `split_hour`. Hours where either series is missing or not finite are
    dropped before summing, as in `scores`. Errors inside a period cancel, so
    the result measures whether each period's total was right. The returned
    Series is the same as `scores`, with `hours` renamed to `periods`; MAE and
    RMSE are in calls per period.
    """
    if by not in ("day", "halfday"):
        raise ValueError('by must be "day" or "halfday"')
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    if not (len(frame) == len(actual) == len(forecast)):
        raise ValueError("frame, actual and forecast must have the same length")
    keep = np.isfinite(actual) & np.isfinite(forecast)
    timestamp = pd.to_datetime(frame["timestamp"]).to_numpy()[keep]
    keys = {"date": pd.DatetimeIndex(timestamp).floor("D")}
    if by == "halfday":
        keys["afternoon"] = pd.DatetimeIndex(timestamp).hour >= split_hour
    periods = pd.DataFrame(
        {**keys, "actual": actual[keep], "forecast": forecast[keep]}
    ).groupby(list(keys))[["actual", "forecast"]].sum()
    return scores(periods["actual"], periods["forecast"]).rename({"hours": "periods"})


def service_slice(frame):
    """Label each hour weekday, weekend, or holiday_reduced.

    A reduced-service holiday is reported on its own, including when it falls
    on a weekend. The roster treats that day differently from an ordinary weekend.
    """
    holiday = frame["service_regime"].to_numpy() == "holiday_reduced"
    weekend = frame["day_of_week"].to_numpy() >= 5
    return np.where(holiday, "holiday_reduced", np.where(weekend, "weekend", "weekday"))


def slice_scores(frame, actual, forecast):
    """Score weekday, weekend, and holiday_reduced hours separately."""
    labels = service_slice(frame)
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    rows = []
    for name in SLICE_ORDER:
        row = scores(actual[labels == name], forecast[labels == name])
        row["slice"] = name
        rows.append(row)
    return pd.DataFrame(rows).set_index("slice")
