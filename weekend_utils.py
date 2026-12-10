"""
Functions for Kira's question: Are weekends more dangerous than weekdays?

Used in weekend_analysis.ipynb. Tested in tests/test_weekend_utils.py.
"""

import numpy as np
import pandas as pd


def add_time_columns(df, date_col):
    """
    Convert a date column to datetime and add day, hour, and weekend columns.

    Parameters
    ----------
    df : pandas.DataFrame
        Raw BPD data.
    date_col : str
        Name of the column with the date and time of each incident.

    Returns
    -------
    pandas.DataFrame
        A copy of df with new columns:
        'datetime' (datetime), 'date' (datetime, time removed),
        'day_name' (str, e.g. 'Saturday'), 'hour' (int, 0-23),
        'is_weekend' (bool, True for Saturday and Sunday).
        Rows where the date could not be read are removed.

    Notes
    -----
    Some BPD files end each timestamp with a timezone offset such as
    "-08:00" (winter) or "-07:00" (daylight saving). The time before the
    offset is already Berkeley local time, so we remove the offset and
    keep the local time.
    """
    df = df.copy()
    text = df[date_col].astype(str).str.replace(r"[+-]\d{2}:\d{2}$", "", regex=True)
    dt = pd.to_datetime(text, errors="coerce", format="mixed")
    if dt.dt.tz is not None:
        dt = dt.dt.tz_convert("America/Los_Angeles").dt.tz_localize(None)
    df["datetime"] = dt
    df = df.dropna(subset=["datetime"])
    df["date"] = df["datetime"].dt.normalize()
    df["day_name"] = df["datetime"].dt.day_name()
    df["hour"] = df["datetime"].dt.hour
    df["is_weekend"] = df["datetime"].dt.day_of_week >= 5
    return df


def count_per_day(df):
    """
    Count incidents for every calendar day, including days with zero incidents.

    Parameters
    ----------
    df : pandas.DataFrame
        Output of add_time_columns.

    Returns
    -------
    pandas.DataFrame
        One row per day with columns 'date' (datetime), 'count' (int),
        and 'is_weekend' (bool).
    """
    counts = df.groupby("date").size()
    all_days = pd.date_range(counts.index.min(), counts.index.max(), freq="D")
    counts = counts.reindex(all_days, fill_value=0)

    daily = pd.DataFrame({"date": all_days, "count": counts.values})
    daily["is_weekend"] = daily["date"].dt.day_of_week >= 5
    return daily


def weekend_vs_weekday(daily):
    """
    Compare the average number of incidents per weekend day and per weekday.

    We compare averages per day (not totals) because a week has
    5 weekdays but only 2 weekend days.

    Parameters
    ----------
    daily : pandas.DataFrame
        Output of count_per_day.

    Returns
    -------
    dict
        'weekday_avg' (float), 'weekend_avg' (float), and
        'ratio' (float, weekend_avg / weekday_avg). A ratio above 1 means
        weekends have more incidents per day.
    """
    weekday_avg = daily[~daily["is_weekend"]]["count"].mean()
    weekend_avg = daily[daily["is_weekend"]]["count"].mean()
    return {
        "weekday_avg": weekday_avg,
        "weekend_avg": weekend_avg,
        "ratio": weekend_avg / weekday_avg,
    }


def permutation_test(daily, n_repeats=5000, seed=159):
    """
    Permutation test for a difference between weekend and weekday averages.

    Null hypothesis: the weekend label does not matter, so the daily counts
    look the same on weekends and weekdays. We shuffle the weekend labels
    many times and see how often a difference as big as the observed one
    shows up by chance.

    Parameters
    ----------
    daily : pandas.DataFrame
        Output of count_per_day.
    n_repeats : int, optional
        Number of shuffles. Default 5000.
    seed : int, optional
        Random seed so results are reproducible. Default 159.

    Returns
    -------
    dict
        'observed_diff' (float, weekend average minus weekday average),
        'p_value' (float, two-sided), and
        'simulated_diffs' (numpy.ndarray of the shuffled differences,
        useful for plotting a histogram).
    """
    rng = np.random.default_rng(seed)
    counts = daily["count"].values
    labels = daily["is_weekend"].values

    def diff_in_means(lab):
        return counts[lab].mean() - counts[~lab].mean()

    observed_diff = diff_in_means(labels)

    simulated_diffs = np.zeros(n_repeats)
    for i in range(n_repeats):
        shuffled = rng.permutation(labels)
        simulated_diffs[i] = diff_in_means(shuffled)

    p_value = np.mean(np.abs(simulated_diffs) >= abs(observed_diff))
    return {
        "observed_diff": observed_diff,
        "p_value": p_value,
        "simulated_diffs": simulated_diffs,
    }


def day_hour_counts(df):
    """
    Make a day-of-week by hour table of incident counts (for a heatmap).

    Parameters
    ----------
    df : pandas.DataFrame
        Output of add_time_columns.

    Returns
    -------
    pandas.DataFrame
        7 rows (Monday to Sunday) by 24 columns (hours 0-23) of counts.
    """
    days = ["Monday", "Tuesday", "Wednesday", "Thursday",
            "Friday", "Saturday", "Sunday"]
    table = pd.crosstab(df["day_name"], df["hour"])
    return table.reindex(index=days, columns=range(24), fill_value=0)
