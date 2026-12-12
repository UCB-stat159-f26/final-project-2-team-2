"""
Functions for Kira's question: Are weekends more dangerous than weekdays?

Used in weekend_analysis.ipynb. Tested in tests/test_weekend_utils.py.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# days in order so tables and charts go mon -> sun
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday",
        "Friday", "Saturday", "Sunday"]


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
    BPD files store times in different ways:
    - Some end with a local offset such as "-08:00" (winter) or "-07:00"
      (daylight saving). The time before the offset is already Berkeley
      local time, so we remove the offset and keep that time.
    - Some are in UTC and end with "+00". We convert those to Berkeley
      time (America/Los_Angeles) so hours and weekdays are correct.
    """
    # copy so we don't mess up the original data
    df = df.copy()

    # get rid of the "-08:00" / "-07:00" at the end of the times
    text = df[date_col].astype(str).str.replace(r"[+-]\d{2}:\d{2}$", "", regex=True)

    # turn the text into real dates (bad ones become blank)
    dt = pd.to_datetime(text, errors="coerce", format="mixed")

    # arrests are in UTC ("+00"), so switch them to berkeley time
    if dt.dt.tz is not None:
        dt = dt.dt.tz_convert("America/Los_Angeles").dt.tz_localize(None)
    df["datetime"] = dt

    # drop rows where the date didn't work
    df = df.dropna(subset=["datetime"])

    # new columns we use later
    df["date"] = df["datetime"].dt.normalize()            # just the date, no time
    df["day_name"] = df["datetime"].dt.day_name()         # like "Saturday"
    df["hour"] = df["datetime"].dt.hour                   # hour 0-23
    df["is_weekend"] = df["datetime"].dt.day_of_week >= 5  # sat = 5, sun = 6
    return df


def filter_years(df, start, end):
    """
    Keep only rows between two dates, so datasets cover the same period.

    Parameters
    ----------
    df : pandas.DataFrame
        Output of add_time_columns.
    start : str
        First date to keep, e.g. "2016-01-01" (included).
    end : str
        Date to stop at, e.g. "2020-01-01" (not included).

    Returns
    -------
    pandas.DataFrame
        Rows with start <= datetime < end.
    """
    # True for rows inside the dates we want
    in_range = (df["datetime"] >= start) & (df["datetime"] < end)
    return df[in_range]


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
    # count incidents on each date
    counts = df.groupby("date").size()

    # add days with 0 incidents too, otherwise the averages come out too high
    all_days = pd.date_range(counts.index.min(), counts.index.max(), freq="D")
    counts = counts.reindex(all_days, fill_value=0)

    # make a table and mark which days are weekends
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
    # average per weekday and per weekend day (~ means "not")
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
    # set the seed so we get the same results every time
    rng = np.random.default_rng(seed)
    counts = daily["count"].values
    labels = daily["is_weekend"].values

    def diff_in_means(lab):
        """Weekend average minus weekday average."""
        return counts[lab].mean() - counts[~lab].mean()

    # the real difference in our data
    observed_diff = diff_in_means(labels)

    # shuffle the weekend labels a bunch of times and save each difference
    simulated_diffs = np.zeros(n_repeats)
    for i in range(n_repeats):
        shuffled = rng.permutation(labels)
        simulated_diffs[i] = diff_in_means(shuffled)

    # p-value = how often a shuffle was as big as the real difference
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
    # count incidents for each day + hour combo
    table = pd.crosstab(df["day_name"], df["hour"])

    # put days in order and fill missing hours with 0
    return table.reindex(index=DAYS, columns=range(24), fill_value=0)


def average_by_day_of_week(daily):
    """
    Average number of incidents for each day of the week.

    Shows Friday on its own, since our weekend definition (Sat and Sun)
    counts Friday as a weekday.

    Parameters
    ----------
    daily : pandas.DataFrame
        Output of count_per_day.

    Returns
    -------
    pandas.Series
        Average daily count indexed by day name, Monday to Sunday.
    """
    # average count for each day of the week
    by_day = daily.groupby(daily["date"].dt.day_name())["count"].mean()

    # put days in order (not alphabetical)
    return by_day.reindex(DAYS)


def plot_permutation_hist(test, title, save_path=None):
    """
    Histogram of shuffled differences with the observed difference marked.

    Parameters
    ----------
    test : dict
        Output of permutation_test.
    title : str
        Chart title, e.g. the dataset name.
    save_path : str or None, optional
        If given, the figure is saved to this file path.

    Returns
    -------
    matplotlib.axes.Axes
        The axes of the plot.
    """
    fig, ax = plt.subplots(figsize=(6, 3.5))

    # blue bars = differences from shuffling (just chance)
    ax.hist(test["simulated_diffs"], bins=40)

    # red line = our real difference
    ax.axvline(test["observed_diff"], color="red", label="observed")

    ax.set_title(f"{title}: shuffled weekend minus weekday differences")
    ax.set_xlabel("Difference in average incidents per day")
    ax.legend()
    fig.tight_layout()

    # save it so the main notebook can use it
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
    return ax


def plot_heatmap(table, title, save_path=None):
    """
    Heatmap of incident counts by day of week (rows) and hour (columns).

    Parameters
    ----------
    table : pandas.DataFrame
        Output of day_hour_counts.
    title : str
        Chart title, e.g. the dataset name.
    save_path : str or None, optional
        If given, the figure is saved to this file path.

    Returns
    -------
    matplotlib.axes.Axes
        The axes of the plot.
    """
    fig, ax = plt.subplots(figsize=(10, 3.5))

    # color = how many incidents at that day and hour
    image = ax.imshow(table, aspect="auto", cmap="viridis")
    fig.colorbar(image, ax=ax, label="Number of incidents")

    # label days and hours
    ax.set_yticks(range(len(table.index)))
    ax.set_yticklabels(table.index)
    ax.set_xticks(range(len(table.columns)))
    ax.set_xticklabels(table.columns)
    ax.set_xlabel("Hour of day")
    ax.set_title(f"{title}: incidents by day and hour")
    fig.tight_layout()

    # save it so the main notebook can use it
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
    return ax
