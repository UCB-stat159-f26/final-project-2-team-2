import os
import sys

import matplotlib
matplotlib.use("Agg")  # so plots don't pop up during tests
import pandas as pd

# so the tests can find weekend_utils.py
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from weekend_utils import (
    add_time_columns,
    filter_years,
    count_per_day,
    weekend_vs_weekday,
    permutation_test,
    day_hour_counts,
    average_by_day_of_week,
    plot_permutation_hist,
    plot_heatmap,
)


def make_week():
    """Fake week (Jan 1-7, 2024): 1 incident each weekday, 3 each weekend day."""
    times = []
    for day in pd.date_range("2024-01-01", "2024-01-07"):
        n = 3 if day.day_of_week >= 5 else 1
        times += [day + pd.Timedelta(hours=22)] * n
    return pd.DataFrame({"occurred": times})


def test_add_time_columns():
    df = pd.DataFrame({"occurred": ["2024-01-06 22:15", "2024-01-08 09:00", "bad"]})
    out = add_time_columns(df, "occurred")
    assert len(out) == 2                      # bad row gets dropped
    assert list(out["day_name"]) == ["Saturday", "Monday"]
    assert list(out["hour"]) == [22, 9]
    assert list(out["is_weekend"]) == [True, False]


def test_add_time_columns_handles_timezone_offsets():
    df = pd.DataFrame({"occurred": ["2021-12-30 23:58:00-08:00",
                                    "2021-07-04 22:10:00-07:00"]})
    out = add_time_columns(df, "occurred")
    assert len(out) == 2
    assert list(out["hour"]) == [23, 22]      # keeps local time


def test_add_time_columns_converts_utc_to_berkeley_time():
    # 2:29am UTC monday = 6:29pm sunday in berkeley
    df = pd.DataFrame({"occurred": ["2026/11/16 02:29:00+00"]})
    out = add_time_columns(df, "occurred")
    assert out.loc[0, "day_name"] == "Sunday"
    assert out.loc[0, "hour"] == 18
    assert out.loc[0, "is_weekend"]


def test_filter_years():
    df = add_time_columns(pd.DataFrame({"occurred": [
        "2015-12-31", "2016-06-01", "2019-12-31", "2020-01-01"]}), "occurred")
    out = filter_years(df, "2016-01-01", "2020-01-01")
    assert list(out["datetime"].dt.year) == [2016, 2019]


def test_count_per_day_includes_zero_days():
    df = add_time_columns(pd.DataFrame({"occurred": ["2024-01-01", "2024-01-03"]}),
                          "occurred")
    daily = count_per_day(df)
    assert list(daily["count"]) == [1, 0, 1]


def test_weekend_vs_weekday():
    daily = count_per_day(add_time_columns(make_week(), "occurred"))
    result = weekend_vs_weekday(daily)
    assert result["weekday_avg"] == 1
    assert result["weekend_avg"] == 3
    assert result["ratio"] == 3


def test_permutation_test_is_reproducible():
    daily = count_per_day(add_time_columns(make_week(), "occurred"))
    a = permutation_test(daily, n_repeats=200, seed=1)
    b = permutation_test(daily, n_repeats=200, seed=1)
    assert a["observed_diff"] == 2
    assert a["p_value"] == b["p_value"]
    assert 0 <= a["p_value"] <= 1
    assert len(a["simulated_diffs"]) == 200


def test_day_hour_counts():
    df = add_time_columns(make_week(), "occurred")
    table = day_hour_counts(df)
    assert table.shape == (7, 24)
    assert table.values.sum() == len(df)
    assert table.loc["Saturday", 22] == 3


def test_average_by_day_of_week():
    daily = count_per_day(add_time_columns(make_week(), "occurred"))
    avg = average_by_day_of_week(daily)
    assert list(avg.index)[0] == "Monday"     # in order, not alphabetical
    assert avg["Monday"] == 1
    assert avg["Saturday"] == 3


def test_plots_save_files(tmp_path):
    df = add_time_columns(make_week(), "occurred")
    test = permutation_test(count_per_day(df), n_repeats=50)

    hist_file = tmp_path / "hist.png"
    heat_file = tmp_path / "heat.png"
    plot_permutation_hist(test, "Fake", save_path=hist_file)
    plot_heatmap(day_hour_counts(df), "Fake", save_path=heat_file)

    assert hist_file.exists()
    assert heat_file.exists()
