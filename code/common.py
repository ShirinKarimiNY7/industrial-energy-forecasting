"""Shared data preparation for topic 46: industrial energy demand forecasting."""
import json, numpy as np, pandas as pd, holidays
SEED = 42
HORIZONS = {1: "15 min", 4: "1 h", 16: "4 h", 96: "24 h"}
STEP = pd.Timedelta("15min")
# A stamp marks the END of its 15-minute interval, so the interval stamped 00:00 on 1 November belongs to
# 31 October. A period (start, end] therefore holds exactly its own calendar days.
TEST_START, TEST_END = pd.Timestamp("2018-11-01"), pd.Timestamp("2019-01-01")
FOLDS = [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in (("2018-08-01", "2018-09-01"), ("2018-09-01", "2018-10-01"), ("2018-10-01", "2018-11-01"))]

def period(idx, start, end):
    """Evaluation rows: target intervals that lie inside the period."""
    return (idx > start) & (idx <= end)

def train_rows(idx, start, h):
    """Training rows: targets already measured when the FIRST forecast of the period is issued.
    The first target is start + 1 step, so its origin is start + (1 - h) steps. This leaves a gap of h - 1 steps."""
    return idx <= start + (1 - h) * STEP

def folds(h):
    """Validation periods. Settings, epochs, models and simple rules are chosen before the first test forecast is issued,
    so outcomes measured after that moment are left out. This shortens the October period by h - 1 intervals."""
    return [(a, min(b, TEST_START + (1 - h) * STEP)) for a, b in FOLDS]

def seq_stats(d, cols, last):
    """Mean and standard deviation from readings up to `last` only."""
    z = d.loc[d.index <= last, cols]; return z.mean(), z.std()

def load(path="data/Steel_industry_data.csv"):
    d = pd.read_csv(path)
    d.columns = ["date", "y", "q_lag", "q_lead", "co2", "pf_lag", "pf_lead", "nsm", "week", "dow", "load"]
    # The file labels the reading that ENDS at 24:00 with the date of the day that just ended.
    # Rows are in true order, so the index is rebuilt instead of sorting on the raw stamp.
    d.index = pd.date_range("2018-01-01 00:15", periods=len(d), freq="15min")
    raw = pd.to_datetime(d["date"], format="%d/%m/%Y %H:%M")
    off = raw.values != d.index.values
    assert off.sum() == 365 and set(raw[off].dt.strftime("%H:%M")) == {"00:00"}
    return d

def day_of(idx):            # calendar day an interval belongs to (stamp marks interval END)
    return (idx - pd.Timedelta("1min")).normalize()

def features(d, h):
    """All predictors are known at origin t; target is y[t+h]. Row index = TARGET time."""
    y = d.y; hol = set(pd.to_datetime(list(holidays.KR(years=[2017, 2018, 2019]).keys())))
    X = {}
    tgt = d.index; day = day_of(tgt)
    m = ((tgt - day).total_seconds() / 60).values
    # calendar of the target interval (known in advance)
    X["cal_minute"] = m
    for k in (1, 2):
        X[f"cal_sin{k}"] = np.sin(2*np.pi*k*m/1440); X[f"cal_cos{k}"] = np.cos(2*np.pi*k*m/1440)
    for w in range(7): X[f"cal_dow{w}"] = (day.dayofweek == w).astype(float)
    isoff = lambda D: (D.isin(hol) | (D.dayofweek == 6)).astype(float)
    X["cal_holiday"] = day.isin(hol).astype(float)
    X["cal_off_prevday"] = isoff(day - pd.Timedelta("1D"))
    X["cal_holiday_prevweek"] = (day - pd.Timedelta("7D")).isin(hol).astype(float)
    # recent load, shifted by h => information up to the origin only
    for l in (0, 1, 2, 3, 7): X[f"rec_lag{l}"] = y.shift(h + l)
    for w in (4, 16, 96): X[f"rec_mean{w}"] = y.shift(h).rolling(w).mean()
    for w in (16, 96): X[f"rec_std{w}"] = y.shift(h).rolling(w).std()
    # same time of day, earlier days (96 >= every horizon, so always available)
    X["sea_day"] = y.shift(96); X["sea_2day"] = y.shift(192); X["sea_week"] = y.shift(672)
    X["sea_mean7"] = sum(y.shift(96*k) for k in range(1, 8)) / 7
    X["sea_daymean_prevweek"] = y.shift(672 - 48).rolling(96).mean() if h <= 624 else np.nan
    # electrical state at the origin
    for c in ("q_lag", "q_lead", "pf_lag", "pf_lead"): X[f"ele_{c}"] = d[c].shift(h)
    X = pd.DataFrame(X, index=tgt)
    ok = X.notna().all(axis=1)
    return X[ok], y[ok]

def save_json(obj, path, **k):
    with open(path, "w") as f: json.dump(obj, f, **k)

def read_json(path):
    with open(path) as f: return json.load(f)

def smape(y, p):
    """Symmetric MAPE in percent (0 to 200). A pair of zeros counts as no error."""
    s = np.abs(y) + np.abs(p); return 200 * np.where(s > 0, np.abs(y - p) / np.where(s > 0, s, 1), 0).mean()

def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p); e = y - p
    return dict(MAE=np.abs(e).mean(), RMSE=np.sqrt((e**2).mean()),
                R2=1 - (e**2).sum()/((y-y.mean())**2).sum(), WAPE=100*np.abs(e).sum()/y.sum(),
                sMAPE=smape(y, p))
