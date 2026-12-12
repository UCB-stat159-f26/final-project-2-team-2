import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from school_calendar_utils import (
    fetch_arcgis_layer,
    utc_ms_to_local,
    load_calendar,
    assign_academic_period,
    daily_counts,
    permutation_test,
    event_window,
    matched_break_comparison,
)

CALENDAR_PATH = os.path.join(os.path.dirname(__file__), "..", "data",
                             "uc_berkeley_academic_calendar.csv")


def write_calendar(tmp_path, rows):
    """Write a small fake calendar CSV and return its path."""
    path = tmp_path / "cal.csv"
    pd.DataFrame(rows, columns=["period", "start_date", "end_date"]).to_csv(
        path, index=False)
    return path


def test_fetch_arcgis_layer_reads_every_page():
    """Fake hub with 3 rows served 2 at a time: all 3 rows must come back."""
    pages = [
        {"features": [{"attributes": {"a": 1}}, {"attributes": {"a": 2}}],
         "exceededTransferLimit": True},
        {"features": [{"attributes": {"a": 3}}]},
    ]
    urls = []

    def fake_fetch(url):
        urls.append(url)
        return pages[len(urls) - 1]

    df = fetch_arcgis_layer("Fake", "d", ["a"], "2022-01-01", "2022-02-01",
                            page_size=2, fetch_json=fake_fetch)
    assert list(df["a"]) == [1, 2, 3]
    assert len(urls) == 2
    assert "resultOffset=2" in urls[1]          # second page starts at row 2


def test_fetch_arcgis_layer_raises_on_error():
    with pytest.raises(RuntimeError):
        fetch_arcgis_layer("Fake", "d", ["a"], "2022-01-01", "2022-02-01",
                           fetch_json=lambda url: {"error": {"code": 400}})


def test_utc_ms_to_local_handles_daylight_saving():
    # 2022-10-18 03:40 UTC is 20:40 the evening before in Berkeley (PDT, -7h)
    # 2012-03-03 21:24 UTC is 13:24 in Berkeley (PST, -8h)
    out = utc_ms_to_local([1666064400000, 1330809840000])
    assert list(out) == [pd.Timestamp("2022-10-17 20:40"),
                         pd.Timestamp("2012-03-03 13:24")]


def test_load_calendar_real_file_has_no_gaps():
    cal = load_calendar(CALENDAR_PATH)
    assert cal["start_date"].min() <= pd.Timestamp("2022-01-01")
    assert cal["end_date"].max() >= pd.Timestamp("2025-12-31")
    assert set(cal["group"]) == {"semester", "welcome_week", "break", "summer"}


def test_load_calendar_rejects_gap(tmp_path):
    path = write_calendar(tmp_path, [
        ["summer", "2024-05-11", "2024-08-20"],
        ["fall_instruction", "2024-08-25", "2024-12-06"],   # gap Aug 21-24
    ])
    with pytest.raises(ValueError):
        load_calendar(path)


def test_assign_academic_period():
    cal = load_calendar(CALENDAR_PATH)
    dates = pd.Series(pd.to_datetime(["2024-07-15 23:30", "2024-03-27 12:00",
                                      "2024-11-28 12:00", "2024-08-21 12:00",
                                      "2030-01-01 12:00"]))
    labels = assign_academic_period(dates, cal)
    assert list(labels[:4]) == ["summer", "spring_break",
                                "thanksgiving_break", "fall_welcome_week"]
    assert pd.isna(labels[4])                           # outside calendar


def test_daily_counts_includes_zero_days_and_trims_range():
    times = pd.Series(pd.to_datetime(["2024-01-01 10:00", "2024-01-01 23:59",
                                      "2024-01-03 00:00", "2023-12-31 12:00"]))
    daily = daily_counts(times, "2024-01-01", "2024-01-04")
    assert list(daily["count"]) == [2, 0, 1, 0]
    assert daily["date"].iloc[0] == pd.Timestamp("2024-01-01")


def test_permutation_test():
    a = [5, 6, 5, 6, 5, 6]
    b = [1, 2, 1, 2, 1, 2]
    r1 = permutation_test(a, b, n_repeats=300, seed=1)
    r2 = permutation_test(a, b, n_repeats=300, seed=1)
    assert r1["observed_diff"] == pytest.approx(4)
    assert r1["ratio"] == pytest.approx(5.5 / 1.5)
    assert r1["p_value"] == r2["p_value"]               # same seed, same answer
    assert r1["p_value"] < 0.05                         # clear difference
    assert len(r1["simulated_diffs"]) == 300


def test_event_window():
    daily = pd.DataFrame({"date": pd.date_range("2024-08-01", "2024-08-31"),
                          "count": range(31)})
    win = event_window(daily, ["2024-08-21"], days_before=2, days_after=1)
    assert list(win["relative_day"]) == [-2, -1, 0, 1]
    assert list(win["count"]) == [18, 19, 20, 21]


def test_matched_break_comparison_uses_same_weekdays():
    # Break is Wed-Sun 2024-11-27..12-01, windows shift by exactly 7 days.
    daily = pd.DataFrame({"date": pd.date_range("2024-11-01", "2024-12-31"),
                          "count": 10})
    brk = (daily["date"] >= "2024-11-27") & (daily["date"] <= "2024-12-01")
    daily.loc[brk, "count"] = 5
    res = matched_break_comparison(daily, "2024-11-27", "2024-12-01")
    assert res["shift_days"] == 7
    assert res["break_mean"] == 5
    assert res["comparison_mean"] == 10
    assert res["ratio"] == pytest.approx(0.5)
