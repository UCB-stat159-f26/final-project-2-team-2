"""Automated tests for the After Dark analysis functions."""

import numpy as np
import pandas as pd

from after_dark_utils import (
    calculate_hourly_distribution,
    calculate_solar_data,
    classify_lighting,
    calculate_lighting_rates
)


def test_hourly_distribution():
    """Verify hourly counts and percentage calculations."""
    stops = pd.DataFrame({"hour": [0, 0, 12, 23]})
    calls = pd.DataFrame({"hour": [0, 12, 12, 23]})

    result = calculate_hourly_distribution(stops, calls)

    assert len(result) == 24
    assert result.loc[0, "Police Stops"] == 2
    assert result.loc[12, "Calls for Service"] == 2
    assert result.loc[5, "Police Stops"] == 0
    assert result.loc[0, "Stops Percentage"] == 50


def test_hourly_percentages():
    """Verify that hourly percentages sum to 100."""
    stops = pd.DataFrame({"hour": [1, 5, 10]})
    calls = pd.DataFrame({"hour": [2, 6, 12, 18]})

    result = calculate_hourly_distribution(stops, calls)

    assert np.isclose(result["Stops Percentage"].sum(), 100)
    assert np.isclose(result["Calls Percentage"].sum(), 100)


def test_solar_date_coverage():
    """Verify that solar data includes every requested date."""
    result = calculate_solar_data(
        "2024-01-01",
        "2025-12-31"
    )

    assert len(result) == 731
    assert result["date"].is_unique
    assert result["sunrise"].notna().all()
    assert result["sunset"].notna().all()


def test_solar_daylight_duration():
    """Verify plausible daylight durations and solar ordering."""
    result = calculate_solar_data()

    assert (result["sunrise"] < result["sunset"]).all()
    assert result["daylight_hours"].between(9, 15).all()


def test_seasonal_daylight():
    """Verify that summer has more daylight than winter."""
    winter = calculate_solar_data(
        "2024-12-21", "2024-12-21"
    )
    summer = calculate_solar_data(
        "2024-06-21", "2024-06-21"
    )

    assert (
        summer["daylight_hours"].iloc[0]
        > winter["daylight_hours"].iloc[0]
    )


def test_lighting_classification():
    """Verify classification before, during, and after daylight."""
    df = pd.DataFrame({
        "datetime": pd.to_datetime([
            "2024-06-01 04:00",
            "2024-06-01 12:00",
            "2024-06-01 23:00"
        ]),
        "sunrise": pd.Timestamp("2024-06-01 06:00"),
        "sunset": pd.Timestamp("2024-06-01 20:00")
    })

    result = classify_lighting(df)

    assert result["lighting"].tolist() == [
        "Darkness", "Daylight", "Darkness"
    ]


def test_lighting_boundaries():
    """Verify that sunrise is inclusive and sunset is exclusive."""
    df = pd.DataFrame({
        "datetime": pd.to_datetime([
            "2024-06-01 06:00",
            "2024-06-01 20:00"
        ]),
        "sunrise": pd.Timestamp("2024-06-01 06:00"),
        "sunset": pd.Timestamp("2024-06-01 20:00")
    })

    result = classify_lighting(df)

    assert result["lighting"].tolist() == [
        "Daylight", "Darkness"
    ]


def test_classification_preserves_input():
    """Verify that classification does not modify the input."""
    df = pd.DataFrame({
        "datetime": [pd.Timestamp("2024-06-01 12:00")],
        "sunrise": [pd.Timestamp("2024-06-01 06:00")],
        "sunset": [pd.Timestamp("2024-06-01 20:00")]
    })

    result = classify_lighting(df)

    assert "lighting" not in df.columns
    assert len(result) == len(df)


def test_lighting_rates():
    """Verify exposure-adjusted rates and rate ratios."""
    counts = pd.DataFrame({
        "Police Stops": [100, 50],
        "Calls for Service": [200, 100]
    }, index=["Daylight", "Darkness"])

    exposure = pd.Series({
        "Daylight": 20,
        "Darkness": 10
    })

    rates, ratios = calculate_lighting_rates(
        counts, exposure
    )

    assert rates.loc["Daylight", "Police Stops"] == 5
    assert rates.loc["Darkness", "Police Stops"] == 5
    assert rates.loc["Daylight", "Calls for Service"] == 10
    assert np.allclose(ratios, 1)


def test_unequal_lighting_rates():
    """Verify that rate ratios reflect unequal hourly frequencies."""
    counts = pd.DataFrame({
        "Police Stops": [100, 25]
    }, index=["Daylight", "Darkness"])

    exposure = pd.Series({
        "Daylight": 20,
        "Darkness": 10
    })

    rates, ratios = calculate_lighting_rates(
        counts, exposure
    )

    assert rates.loc["Daylight", "Police Stops"] == 5
    assert rates.loc["Darkness", "Police Stops"] == 2.5
    assert ratios["Police Stops"] == 0.5
