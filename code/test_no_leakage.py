"""Automatic checks. Run from the project folder: python -m pytest code/test_no_leakage.py -q"""
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
import pytest
from common import *
d = load(); STARTS = [a for a, _ in FOLDS] + [TEST_START]

@pytest.mark.parametrize("h", HORIZONS)
@pytest.mark.parametrize("start", STARTS)
def test_training_targets_are_known_at_first_origin(h, start):
    X, _ = features(d, h); last = X.index[train_rows(X.index, start, h)][-1]; first = X.index[X.index > start][0]
    assert last <= first - h * STEP

@pytest.mark.parametrize("h", HORIZONS)
def test_tuning_outcomes_are_known_at_first_test_origin(h):
    """Settings, epochs, models and simple rules must be chosen before the first test forecast is issued."""
    origin = d.index[period(d.index, TEST_START, TEST_END)][0] - h * STEP; ends = [d.index[period(d.index, a, b)][-1] for a, b in folds(h)]
    assert len(ends) == 3 and max(ends) == origin and ends[:2] == [b for _, b in FOLDS[:2]]

@pytest.mark.parametrize("h", HORIZONS)
def test_inputs_do_not_use_the_future(h):
    """Change every reading after an origin; inputs of forecasts issued up to that origin must not move."""
    t0 = pd.Timestamp("2018-10-10 13:30"); e = d.copy(); cols = ["y", "q_lag", "q_lead", "pf_lag", "pf_lead", "co2"]
    e.loc[e.index > t0, cols] = 1e6; A, _ = features(d, h); B, _ = features(e, h); m = A.index - h * STEP <= t0
    pd.testing.assert_frame_equal(A[m], B[m]); assert not A[~m].equals(B[~m])

def test_scaler_uses_training_rows_only():
    last = pd.Timestamp("2018-08-31"); e = d.copy(); e.loc[e.index > last, "y"] = 1e6
    assert seq_stats(d, ["y"], last)[0].equals(seq_stats(e, ["y"], last)[0]) and seq_stats(d, ["y"], last)[1].equals(seq_stats(e, ["y"], last)[1])

def test_test_period_is_61_complete_days():
    i = d.index[period(d.index, TEST_START, TEST_END)]; n = pd.Series(1, i).groupby(day_of(i)).sum()
    assert len(i) == 61 * 96 and (n == 96).all() and n.index[0] == pd.Timestamp("2018-11-01") and n.index[-1] == pd.Timestamp("2018-12-31")

def test_saved_predictions():
    P = pd.read_csv("results/all_predictions.csv", parse_dates=["target_time"]).set_index(["h", "target_time"]); T = pd.read_csv("results/test_scores.csv").set_index(["h", "model"])
    assert len(P) == 4 * 5856 and P.notna().all().all() and not P.index.duplicated().any()
    for (h, m), r in T.iterrows():
        for k, v in metrics(P.loc[h].y, P.loc[h][m]).items(): assert abs(v - r[k]) < 1e-8

def test_intervals_are_valid():
    I = pd.read_csv("results/interval_series.csv"); assert (I.lo <= I.hi).all() and len(I) == 4 * 5856

def test_hourly_inputs_do_not_use_the_future():
    """Forecasts issued at 00:00 of a day must not change when that day and later days change."""
    import run_hourly as R
    q = 310; before = R.rows(q*24).copy(); keep = R.y1.copy(); R.y1[q*24:] = 1e6
    try: assert np.array_equal(before, R.rows(q*24)) and not np.array_equal(R.rows((q+1)*24)[:, -6], before[:, -6])
    finally: R.y1[:] = keep

def test_hourly_rolling_window():
    import run_hourly as R
    for se in (R.VAL, R.TEST):
        b = R.blocks(se); assert b[0][0] == se[0] and b[-1][1] == se[1] and all(x[1] == y[0] for x, y in zip(b, b[1:])) and b[0][0] - R.WINDOW >= 7
    assert R.VAL[1] == R.TEST[0]

def test_hourly_predictions():
    P = pd.read_csv("results/hourly_predictions.csv"); T = pd.read_csv("results/hourly_scores.csv").set_index(["level", "model"]); D = P.drop(columns="hour").groupby("day").sum()
    assert len(P) == 61 * 24 and P.notna().all().all() and abs(P.actual.sum() - d.y[period(d.index, TEST_START, TEST_END)].sum()) < 1
    for m in P.columns[3:]:
        assert abs(metrics(P.actual, P[m])["MAE"] - T.loc[("hourly", m), "MAE"]) < 1e-2 and abs(metrics(D.actual, D[m])["MAE"] - T.loc[("daily", m), "MAE"]) < 1e-1
