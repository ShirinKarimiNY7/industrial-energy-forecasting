"""Leakage audit, ablation, time-stamp check and prediction intervals (random forest settings come from run_models.py)."""
import json, warnings; warnings.filterwarnings("ignore")
import lightgbm as lgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from common import *
d = load(); s = pd.read_csv("results/settings.csv"); LEAF = {r.h: json.loads(r.params)["min_samples_leaf"] for r in s[s.model == "Random forest"].itertuples()}
RF = lambda h: RandomForestRegressor(n_estimators=200, max_features=.33, min_samples_leaf=LEAF[h], n_jobs=2, random_state=SEED)
cut = lambda X, h: (train_rows(X.index, TEST_START, h), period(X.index, TEST_START, TEST_END))
# 1. leakage: same model, inputs known at the origin vs plus same-time meters; split in time vs shuffled
rows = []
for h in (1, 96):
    X, y = features(d, h); leak = d.loc[X.index, ["co2", "q_lag", "q_lead", "pf_lag", "pf_lead"]].add_prefix("same_time_"); t, v = cut(X, h)
    a, b = train_test_split(np.arange(len(X)), test_size=int(v.sum()), random_state=SEED, shuffle=True)
    for inp, Z in (("known at origin", X), ("plus same-time meters", X.join(leak))):
        for sp, tr, te in (("chronological", np.where(t)[0], np.where(v)[0]), ("shuffled", a, b)):
            rows.append(dict(h=h, inputs=inp, split=sp, **metrics(y.iloc[te], RF(h).fit(Z.iloc[tr], y.iloc[tr]).predict(Z.iloc[te]).clip(0)))); print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv("results/leakage.csv", index=False)
# 2. ablation
rows = []
for h in HORIZONS:
    X, y = features(d, h); t, v = cut(X, h)
    for g, pre in (("none", "zz"), ("recent load", "rec_"), ("same time, earlier days", "sea_"), ("calendar", "cal_"), ("electrical state", "ele_")):
        Z = X[[k for k in X if not k.startswith(pre)]]; rows.append(dict(h=h, removed=g, **metrics(y[v], RF(h).fit(Z[t], y[t]).predict(Z[v]).clip(0)))); print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv("results/ablation.csv", index=False)
# 3. time stamps: what happens if rows are sorted on the written date
raw = pd.to_datetime(d["date"], format="%d/%m/%Y %H:%M"); e = d.iloc[np.argsort(raw.values, kind="stable")].copy(); e.index = pd.date_range("2018-01-01 00:00", periods=len(e), freq="15min")
rows = []
for n, z in (("true order", d), ("sorted on written date", e)):
    X, y = features(z, 1); t, v = cut(X, 1); p = pd.Series(RF(1).fit(X[t], y[t]).predict(X[v]).clip(0), X.index[v]); near = (p.index.hour*60+p.index.minute) <= 15
    rows.append(dict(order=n, MAE_all=metrics(y[v], p)["MAE"], MAE_midnight=metrics(y[v][near], p[near])["MAE"])); print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv("results/timestamp.csv", index=False)
# 4. 90% intervals: quantile models (January-August), conformal correction (September-October), test (November-December)
rows, keep = [], []; CAL = pd.Timestamp("2018-09-01")
for h in HORIZONS:
    X, y = features(d, h); a = train_rows(X.index, CAL, h); b = (X.index > CAL) & train_rows(X.index, TEST_START, h); c = period(X.index, TEST_START, TEST_END)
    q = [lgb.LGBMRegressor(objective="quantile", alpha=al, n_estimators=300, learning_rate=.04, num_leaves=31, min_child_samples=40, subsample=.8, subsample_freq=1, colsample_bytree=.6, random_state=SEED, n_jobs=2, verbose=-1).fit(X[a], y[a]) for al in (.05, .95)]
    def bounds(m):                       # sorting the two quantiles removes crossing before calibration
        z = np.column_stack([k.predict(X[m]) for k in q]); return int((z[:, 0] > z[:, 1]).sum()), *np.sort(z, axis=1).T
    _, l, u = bounds(b); Q = np.quantile(np.maximum(l-y[b], y[b]-u), min(1, .9*(1+1/b.sum()))); n, lo, hi = bounds(c); lo2, hi2 = (lo-Q).clip(0), (hi+Q).clip(0)
    assert (lo2 <= hi2).all(); cov = lambda l, u: 100*((y[c] >= l) & (y[c] <= u)).mean()
    rows.append(dict(h=h, crossed_before_sorting=n, raw_cov=cov(lo.clip(0), hi.clip(0)), conf_cov=cov(lo2, hi2), Q=Q, width=(hi2-lo2).mean())); print(rows[-1], flush=True)
    keep.append(pd.DataFrame(dict(h=h, y=y[c], lo=lo2, hi=hi2), index=X.index[c]))
pd.DataFrame(rows).to_csv("results/intervals.csv", index=False); pd.concat(keep).to_csv("results/interval_series.csv", index_label="target_time")
