"""
Functions for Hasti's question: Does the UC Berkeley school calendar affect crime?

Used in school_calendar_1_data.ipynb and school_calendar_2_analysis.ipynb.
Tested in tests/test_school_calendar_utils.py.
"""

import json
import math
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

# Base address of the BPD Transparency Hub data services (ArcGIS REST API).
ARCGIS_BASE = ("https://services7.arcgis.com/vIHhVXjE1ToSg0Fz/arcgis/"
               "rest/services/")

# Which academic periods count as "students in session" vs. "students away".
PERIOD_GROUPS = {
    "fall_instruction": "semester",
    "spring_instruction": "semester",
    "fall_rrr_finals": "semester",
    "spring_rrr_finals": "semester",
    "fall_welcome_week": "welcome_week",
    "thanksgiving_break": "break",
    "winter_break": "break",
    "spring_break": "break",
    "summer": "summer",
}


def _fetch_json(url):
    """Download a URL and return the parsed JSON (small helper, not tested)."""
    with urllib.request.urlopen(url, timeout=60) as response:
        return json.load(response)


def fetch_arcgis_layer(service, date_field, out_fields, start, end,
                       page_size=1000, fetch_json=_fetch_json):
    """
    Download all rows of a BPD Transparency Hub dataset between two dates.

    The hub only returns 1000 rows per request, so we ask for the data
    one page at a time until a page comes back with no more rows.

    Parameters
    ----------
    service : str
        Name of the hub data service, e.g. "Berkeley_PD_Cases_2016_to_Current".
    date_field : str
        Name of the date column used to filter rows, e.g. "Occurred_Datetime".
    out_fields : list of str
        Columns to download. Downloading only the columns we need keeps the
        files small.
    start, end : str
        Dates in "YYYY-MM-DD" format. Rows with start <= date < end are kept.
        The hub stores times in UTC, so pass a range one day wider than you
        need and filter again after converting to Berkeley time.
    page_size : int, optional
        Rows per request. Default 1000 (the hub's maximum).
    fetch_json : callable, optional
        Function that takes a URL and returns parsed JSON. Only changed in
        tests, so the tests do not need the internet.

    Returns
    -------
    pandas.DataFrame
        One row per record, with the columns in out_fields.
    """
    url = ARCGIS_BASE + service + "/FeatureServer/0/query"
    where = (f"{date_field} >= TIMESTAMP '{start} 00:00:00' AND "
             f"{date_field} < TIMESTAMP '{end} 00:00:00'")
    rows = []
    offset = 0
    while True:
        params = {
            "where": where,
            "outFields": ",".join(out_fields),
            "orderByFields": "ObjectId",
            "resultOffset": offset,
            "resultRecordCount": page_size,
            "f": "json",
        }
        page = fetch_json(url + "?" + urllib.parse.urlencode(params))
        if "error" in page:
            raise RuntimeError(f"Hub returned an error: {page['error']}")
        features = page.get("features", [])
        rows += [f["attributes"] for f in features]
        if not features or not page.get("exceededTransferLimit", False):
            break
        offset += len(features)
    return pd.DataFrame(rows, columns=out_fields)


def utc_ms_to_local(values, tz="America/Los_Angeles"):
    """
    Convert hub timestamps (milliseconds since 1970, in UTC) to Berkeley time.

    Parameters
    ----------
    values : pandas.Series or array-like of int
        Timestamps in milliseconds since 1970-01-01 UTC, as the hub returns them.
    tz : str, optional
        Time zone to convert to. Default "America/Los_Angeles".

    Returns
    -------
    pandas.Series
        Local date-times without time zone information (datetime64).
        Missing values stay missing (NaT).

    Notes
    -----
    Daylight saving time is handled automatically: a UTC time is 8 hours
    ahead of Berkeley in winter and 7 hours ahead in summer.
    """
    utc = pd.to_datetime(pd.Series(values), unit="ms", utc=True)
    return utc.dt.tz_convert(tz).dt.tz_localize(None)


def load_calendar(path):
    """
    Read the UC Berkeley academic calendar file and check it has no gaps.

    Parameters
    ----------
    path : str or pathlib.Path
        CSV with columns 'period', 'start_date', 'end_date' (inclusive dates).

    Returns
    -------
    pandas.DataFrame
        The calendar sorted by start date, with 'start_date' and 'end_date'
        as datetimes and a 'group' column from PERIOD_GROUPS.

    Raises
    ------
    ValueError
        If two periods overlap, a period is left out between two others,
        a period ends before it starts, or a period name is unknown.
    """
    cal = pd.read_csv(path, parse_dates=["start_date", "end_date"])
    cal = cal.sort_values("start_date").reset_index(drop=True)

    unknown = set(cal["period"]) - set(PERIOD_GROUPS)
    if unknown:
        raise ValueError(f"Unknown period names: {sorted(unknown)}")
    if (cal["end_date"] < cal["start_date"]).any():
        raise ValueError("A period ends before it starts.")

    next_start = cal["start_date"].shift(-1)
    expected = cal["end_date"] + pd.Timedelta(days=1)
    bad = (next_start != expected) & next_start.notna()
    if bad.any():
        row = cal[bad].iloc[0]
        raise ValueError(f"Gap or overlap after {row['period']} "
                         f"ending {row['end_date'].date()}.")

    cal["group"] = cal["period"].map(PERIOD_GROUPS)
    return cal


def assign_academic_period(dates, calendar):
    """
    Label each date with the academic period it falls in.

    Parameters
    ----------
    dates : pandas.Series of datetime
        Dates (any time of day is ignored).
    calendar : pandas.DataFrame
        Output of load_calendar.

    Returns
    -------
    pandas.Series of str
        Period name for each date (e.g. 'summer', 'spring_break'),
        or NaN if the date is outside the calendar.
    """
    days = pd.Series(pd.to_datetime(dates)).dt.normalize()
    labels = pd.Series(np.nan, index=days.index, dtype=object)
    for _, row in calendar.iterrows():
        inside = (days >= row["start_date"]) & (days <= row["end_date"])
        labels[inside] = row["period"]
    return labels


def daily_counts(datetimes, start, end):
    """
    Count incidents for every day from start to end, including zero days.

    Parameters
    ----------
    datetimes : pandas.Series of datetime
        One value per incident (local time).
    start, end : str
        First and last day to include ("YYYY-MM-DD", both inclusive).
        Incidents outside this range are dropped.

    Returns
    -------
    pandas.DataFrame
        One row per day with columns 'date' (datetime) and 'count' (int).
    """
    all_days = pd.date_range(start, end, freq="D")
    days = pd.Series(pd.to_datetime(datetimes)).dt.normalize()
    counts = days.value_counts().reindex(all_days, fill_value=0)
    return pd.DataFrame({"date": all_days, "count": counts.values.astype(int)})


def permutation_test(values_a, values_b, n_repeats=5000, seed=159):
    """
    Permutation test for a difference in average daily counts of two groups.

    Null hypothesis: the group label does not matter, so the days in both
    groups come from the same distribution. We shuffle the labels many
    times and see how often a difference as big as the observed one
    happens by chance.

    Parameters
    ----------
    values_a, values_b : array-like of numbers
        Daily counts for group A (e.g. semester days) and group B
        (e.g. summer days).
    n_repeats : int, optional
        Number of shuffles. Default 5000.
    seed : int, optional
        Random seed so results are reproducible. Default 159.

    Returns
    -------
    dict
        'mean_a', 'mean_b' (float), 'observed_diff' (float, mean_a - mean_b),
        'ratio' (float, mean_a / mean_b), 'p_value' (float, two-sided), and
        'simulated_diffs' (numpy.ndarray, for a histogram).
    """
    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)
    pooled = np.concatenate([a, b])
    rng = np.random.default_rng(seed)

    observed = a.mean() - b.mean()
    simulated = np.zeros(n_repeats)
    for i in range(n_repeats):
        shuffled = rng.permutation(pooled)
        simulated[i] = shuffled[:len(a)].mean() - shuffled[len(a):].mean()

    return {
        "mean_a": a.mean(),
        "mean_b": b.mean(),
        "observed_diff": observed,
        "ratio": a.mean() / b.mean(),
        "p_value": np.mean(np.abs(simulated) >= abs(observed)),
        "simulated_diffs": simulated,
    }


def event_window(daily, event_dates, days_before=21, days_after=20,
                 value_col="count"):
    """
    Line up daily counts around events (e.g. each year's move-in day).

    Parameters
    ----------
    daily : pandas.DataFrame
        Must have a 'date' column (datetime) and a value column.
    event_dates : list of str or datetime
        One date per event. Day 0 is the event date itself.
    days_before, days_after : int, optional
        How many days to keep before and after each event.
        Defaults 21 and 20 (three weeks on each side, counting day 0
        as part of "after").
    value_col : str, optional
        Column to keep. Default 'count'.

    Returns
    -------
    pandas.DataFrame
        Columns 'event_date' (datetime), 'relative_day' (int, negative =
        before the event), 'date' (datetime), and value_col.
    """
    pieces = []
    for event in pd.to_datetime(event_dates):
        lo = event - pd.Timedelta(days=days_before)
        hi = event + pd.Timedelta(days=days_after)
        window = daily[(daily["date"] >= lo) & (daily["date"] <= hi)]
        window = window[["date", value_col]].copy()
        window["relative_day"] = (window["date"] - event).dt.days
        window["event_date"] = event
        pieces.append(window)
    out = pd.concat(pieces, ignore_index=True)
    return out[["event_date", "relative_day", "date", value_col]]


def matched_break_comparison(daily, start, end, value_col="count"):
    """
    Compare a break with equally long windows just before and just after it.

    The comparison windows are shifted by a whole number of weeks, so they
    contain the same days of the week as the break. This matters because
    a break that includes two weekends should be compared with periods
    that also include two weekends.

    Parameters
    ----------
    daily : pandas.DataFrame
        Must have a 'date' column (datetime) and a value column.
    start, end : str or datetime
        First and last day of the break (both inclusive).
    value_col : str, optional
        Column to average. Default 'count'.

    Returns
    -------
    dict
        'break_mean', 'before_mean', 'after_mean', 'comparison_mean'
        (average of before and after), 'ratio' (break_mean /
        comparison_mean), and 'shift_days' (int, how far the windows moved).
    """
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    length = (end - start).days + 1
    shift = pd.Timedelta(days=7 * math.ceil(length / 7))

    def window_mean(lo, hi):
        rows = daily[(daily["date"] >= lo) & (daily["date"] <= hi)]
        return rows[value_col].mean()

    break_mean = window_mean(start, end)
    before_mean = window_mean(start - shift, end - shift)
    after_mean = window_mean(start + shift, end + shift)
    comparison = (before_mean + after_mean) / 2
    return {
        "break_mean": break_mean,
        "before_mean": before_mean,
        "after_mean": after_mean,
        "comparison_mean": comparison,
        "ratio": break_mean / comparison,
        "shift_days": shift.days,
    }
