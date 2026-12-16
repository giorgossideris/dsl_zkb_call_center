"""The weekday-and-hour mean, using only calls from earlier hours.

The forecast for an hour is the mean of Entered at that weekday and clock
hour in a reference history. The reference is the training rows for that
comparison, not the hours being scored. A weekday and hour that never appears
in the reference falls back to the reference mean.
"""

import numpy as np
import pandas as pd


def weekday_hour_mean(reference, frame):
    """Return the weekday-and-hour mean of `reference`, aligned to `frame`.

    `reference` must contain `day_of_week`, `hour`, and `Entered`, and must
    not include the rows being scored. `frame` must contain `day_of_week`
    and `hour`.
    """
    if reference.empty:
        raise ValueError("The reference history is empty.")
    profile = reference.groupby(["day_of_week", "hour"])["Entered"].mean()
    keys = pd.MultiIndex.from_frame(frame[["day_of_week", "hour"]])
    forecast = profile.reindex(keys).to_numpy(dtype=float)
    fallback = float(reference["Entered"].mean())
    return np.where(np.isnan(forecast), fallback, forecast)
