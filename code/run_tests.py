"""Scores, model selection and paired moving-block bootstrap (blocks of 3, 7 and 14 days, Holm correction)."""
import json
from common import *
P = pd.read_csv("results/predictions.csv", parse_dates=["target_time"]).set_index(["h", "target_time"])
P["LSTM"] = pd.read_csv("results/lstm.csv", parse_dates=["target_time"]).set_index(["h", "target_time"])["LSTM"]
assert P.notna().all().all() and not P.index.duplicated().any()
P.to_csv("results/all_predictions.csv"); models = [c for c in P if c != "y"]
T = pd.DataFrame([dict(h=h, model=m, **metrics(g.y, g[m])) for h, g in P.groupby(level=0) for m in models]); T.to_csv("results/test_scores.csv", index=False)
S = T.set_index(["h", "model"]).MAE
# tuning error: mean MAE over August, September and October
c = pd.read_csv("results/cv.csv").groupby(["h", "model", "params"]).MAE.mean().groupby(["model", "h"]).min().unstack()
c.loc["LSTM"] = pd.read_csv("results/lstm_settings.csv").set_index("h").tuning_MAE; c["mean"] = c.mean(axis=1); c = c.sort_values("mean"); c.to_csv("results/tuning_errors.csv"); print(c.round(3))
chosen = {h: c[h].idxmin() for h in HORIZONS}; print("selected on August-October:", chosen)      # one model per horizon, before looking at the test months
naive = {h: min((n for n in models if "naive" in n or n == "Persistence"), key=lambda n: c.loc[n, h]) for h in HORIZONS}      # baseline also chosen on the tuning months
rng = np.random.default_rng(SEED); rows = []; B = 20000
def boot(h, a, b, L):
    g = P.loc[h]; D = ((g.y-g[a]).abs()-(g.y-g[b]).abs()).groupby(day_of(g.index)).mean().values; n = len(D); assert n == 61
    st = rng.integers(0, n-L+1, (B, int(np.ceil(n/L)))); m = D[(st[..., None]+np.arange(L)).reshape(B, -1)[:, :n]].mean(1); k = D.mean()
    return dict(h=h, a=a, b=b, block=L, diff=k, lo=np.quantile(m, .025), hi=np.quantile(m, .975), p=(1+(np.abs(m-m.mean()) >= abs(k)).sum())/(B+1))
A1, A2, RF_ = "LightGBM (absolute loss)", "LightGBM (squared loss)", "Random forest"
for L in (3, 7, 14):
    for h in HORIZONS:
        for k, a, b in (("selected vs baseline", chosen[h], naive[h]), ("LSTM vs random forest", "LSTM", RF_), ("LightGBM absolute vs squared", A1, A2), ("LSTM vs LightGBM absolute", "LSTM", A1)): rows.append(dict(test=k, **boot(h, a, b, L)))
R = pd.DataFrame(rows); R["p_holm"] = 1.0
for L, g in R.groupby("block"):
    o = g.p.sort_values(); R.loc[o.index, "p_holm"] = np.minimum(1, np.maximum.accumulate(o.values*np.arange(len(o), 0, -1)))
R.to_csv("results/bootstrap.csv", index=False)
print(R[R.block == 7].round(3).to_string()); w = R.pivot_table(index=["test", "h"], columns="block", values=["lo", "hi", "p_holm"]).round(3); print(w.to_string())
print("baseline per horizon:", naive); print(T.pivot(index="model", columns="h", values="MAE").round(3)); print(T.pivot(index="model", columns="h", values="R2").round(3)); print(T.pivot(index="model", columns="h", values="RMSE").round(2)); print(T.pivot(index="model", columns="h", values="WAPE").round(1))
gain = {h: 100*(1-S[h, chosen[h]]/S[h, naive[h]]) for h in HORIZONS}; print("gain", gain)
# error analysis of the selected model, 24 h ahead
M = chosen[96]; g = P.loc[96]; e = g[M]-g.y; hi = g.y >= 50
E = dict(test_mean=g.y.mean(), n_high=100*hi.mean(), share_error_high=100*e.abs()[hi].sum()/e.abs().sum(), bias_high=e[hi].mean(), bias=e.mean(), bias_l1=(g[A1]-g.y).mean(), bias_high_l1=(g[A1]-g.y)[hi].mean(), naive=naive, chosen=chosen, gain=gain)
# exploratory: would the 15-minute forecast announce a rise above 50 kWh? (reading before below 50, next reading 50 or more)
g1 = P.loc[1]; before = load().y.shift(1)[g1.index]; el = before < 50; on, al = el & (g1.y >= 50), el & (g1[chosen[1]] >= 50)
E["alarm"] = dict(cases=int(el.sum()), rises=int(on.sum()), found=int((on & al).sum()), missed=int((on & ~al).sum()), false=int((al & ~on).sum()))
pd.DataFrame([dict(model=m, cases=int(el.sum()), rises=int(on.sum()), found=int((on & a).sum()), missed=int((on & ~a).sum()), false_alarms=int((a & ~on).sum())) for m in ("LightGBM (absolute loss)", "Random forest", "Seasonal naive (week)") for a in [el & (g1[m] >= 50)]]).to_csv("results/alarm_check.csv", index=False)
g4 = P.loc[96]; hi = g4.y >= 50; pd.DataFrame([dict(model=m, bias_all=(g4[m]-g4.y).mean(), bias_high_load=(g4[m]-g4.y)[hi].mean(), n_high_load=int(hi.sum())) for m in ("LSTM", "LightGBM (absolute loss)", "LightGBM (squared loss)")]).to_csv("results/high_load_bias.csv", index=False)
w = slice("2018-11-26 00:15", "2018-12-03 00:00"); hr = lambda s: s[w].resample("1h", closed="right", label="left").sum().round(1); y, p = hr(g.y), hr(g[M])
E["week"] = dict(t=[t.strftime("%a %d") for t in y.index], y=y.tolist(), p=p.tolist()); json.dump(E, open("results/errors.json", "w"), default=float); E.pop("week"); print(E)
