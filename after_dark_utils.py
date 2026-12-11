"""Reusable functions for the Berkeley After Dark analysis.

These functions support temporal aggregation, solar calculations,
lighting classification, and exposure-adjusted incident rates.
"""

import numpy as np
import pandas as pd
from astral import LocationInfo
from astral.sun import sun


def calculate_hourly_distribution(stops, calls):
    """Calculate hourly incident counts and percentage distributions.

    Parameters
    ----------
    stops : pandas.DataFrame
        Cleaned police stop records containing an hour column.
    calls : pandas.DataFrame
        Cleaned calls for service containing an hour column.

    Returns
    -------
    pandas.DataFrame
        Incident counts and percentages for all 24 hours.

    Notes
    -----
    Both input datasets must contain at least one incident.
    Percentages allow comparison between datasets of different sizes.
    """
    hourly = pd.DataFrame({
        "Police Stops": stops.groupby("hour").size(),
        "Calls for Service": calls.groupby("hour").size()
    }).reindex(range(24), fill_value=0).fillna(0)

    hourly["Stops Percentage"] = (
        hourly["Police Stops"] / len(stops) * 100
    )

    hourly["Calls Percentage"] = (
        hourly["Calls for Service"] / len(calls) * 100
    )

    return hourly


def calculate_solar_data(start="2024-01-01", end="2025-12-31"):
    """Calculate daily sunrise, sunset, and daylight duration.

    Parameters
    ----------
    start : str
        First calendar date, inclusive.
    end : str
        Last calendar date, inclusive.

    Returns
    -------
    pandas.DataFrame
        Calendar dates, local sunrise and sunset timestamps,
        and daylight duration measured in hours.

    Notes
    -----
    Solar times are estimated using representative Berkeley
    coordinates and the America/Los_Angeles timezone.
    """
    berkeley = LocationInfo(
        "Berkeley",
        "USA",
        "America/Los_Angeles",
        37.8715,
        -122.2730
    )

    solar_records = []

    # Calculate solar times separately for each calendar date
    # to account for seasonal variation in daylight duration.
    for date in pd.date_range(start, end):
        solar = sun(
            berkeley.observer,
            date=date.date(),
            tzinfo=berkeley.timezone
        )

        solar_records.append({
            "date": date,
            "sunrise": solar["sunrise"].replace(tzinfo=None),
            "sunset": solar["sunset"].replace(tzinfo=None)
        })

    solar_data = pd.DataFrame(solar_records)

    solar_data["daylight_hours"] = (
        solar_data["sunset"] - solar_data["sunrise"]
    ).dt.total_seconds() / 3600

    return solar_data


def classify_lighting(df):
    """Classify incidents as occurring during daylight or darkness.

    Parameters
    ----------
    df : pandas.DataFrame
        Incident records containing datetime, sunrise, and
        sunset columns in consistent local time, with no
        missing timestamps.

    Returns
    -------
    pandas.DataFrame
        Copy of the input with an additional lighting column.

    Notes
    -----
    Daylight includes sunrise but excludes sunset.
    Darkness includes all remaining times.
    """
    df = df.copy()

    daylight = (
        (df["datetime"] >= df["sunrise"]) &
        (df["datetime"] < df["sunset"])
    )

    df["lighting"] = np.where(
        daylight,
        "Daylight",
        "Darkness"
    )

    return df


def calculate_lighting_rates(lighting_summary, exposure_hours):
    """Calculate exposure-adjusted incident rates and rate ratios.

    Parameters
    ----------
    lighting_summary : pandas.DataFrame
        Incident counts indexed by Daylight and Darkness.
    exposure_hours : pandas.Series
        Positive total exposure hours for each lighting category.

    Returns
    -------
    tuple of pandas.DataFrame and pandas.Series
        Average incidents per hour and darkness-to-daylight
        rate ratios for each incident type.

    Notes
    -----
    Normalizing by exposure hours accounts for unequal
    daylight and darkness durations. Rate ratios require
    nonzero daylight incident rates.
    """
    lighting_rates = lighting_summary.div(
        exposure_hours,
        axis=0
    )

    rate_ratios = (
        lighting_rates.loc["Darkness"] /
        lighting_rates.loc["Daylight"]
    )

    return lighting_rates, rate_ratios
