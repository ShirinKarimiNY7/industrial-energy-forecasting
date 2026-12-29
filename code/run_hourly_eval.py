"""Scores, hypothesis tests and error analysis for the hourly and daily experiment."""
import json
from run_hourly import *
R = {n: np.load(f"results/hourly/{n}.npy") for n in ("SARIMA", "SARIMA + calendar", "XGBoost", "LightGBM", "LSTM")}
naive = lambda se, k: np.stack([Y[q-k] for q in range(*se)])
F = {"Same hour yesterday": naive(TEST, 1), "Same hour last week": naive(TEST, 7)}; seeds = {}
for n, f in R.items(): F[n] = f.mean(0) if f.ndim == 3 else f; seeds[n] = f if f.ndim == 3 else None       # mean forecast of three seeds
A = Y[TEST[0]:TEST[1]]; rows_ = []
for n, f in F.items():
    for lv, a, p in (("hourly", A.ravel(), f.ravel()), ("daily", A.sum(1), f.sum(1))):
        sd = np.std([np.abs((g if lv == "hourly" else g.sum(1)) - (A if lv == "hourly" else A.sum(1))).mean() for g in seeds[n]], ddof=1) if seeds.get(n) is not None else np.nan
        rows_.append(dict(level=lv, model=n, **metrics(a, p), seed_SD_MAE=sd))
T = pd.DataFrame(rows_); T.to_csv("results/hourly_scores.csv", index=False); print(T.round(3).to_string())
val = {k: np.abs(naive(VAL, k)-Y[VAL[0]:VAL[1]]).mean() for k in (1, 7)}; vald = {k: np.abs((naive(VAL, k)-Y[VAL[0]:VAL[1]]).sum(1)).mean() for k in (1, 7)}; print("simple rules on Sep-Oct", val, vald)
base = {"hourly": "Same hour last week" if val[7] < val[1] else "Same hour yesterday", "daily": "Same hour last week" if vald[7] < vald[1] else "Same hour yesterday"}
rng = np.random.default_rng(SEED); B = 20000; out = []; n = 61; L = 7
def boot(D):
    st = rng.integers(0, n-L+1, (B, int(np.ceil(n/L)))); m = D[(st[..., None]+np.arange(L)).reshape(B, -1)[:, :n]].mean(1); k = D.mean(); return k, *np.quantile(m, [.025, .975]), (1+(np.abs(m-m.mean()) >= abs(k)).sum())/(B+1)
for lv in ("hourly", "daily"):
    E = {k: (np.abs(f-A).mean(1) if lv == "hourly" else np.abs(f.sum(1)-A.sum(1))) for k, f in F.items()}
    for a, b in (("XGBoost", "SARIMA"), ("LSTM", "SARIMA"), ("XGBoost", "SARIMA + calendar"), ("LSTM", "SARIMA + calendar"), ("XGBoost", base[lv]), ("LSTM", base[lv]), ("LSTM", "XGBoost")): out.append(dict(level=lv, a=a, b=b, **dict(zip(("diff", "lo", "hi", "p"), boot(E[a]-E[b])))))
O = pd.DataFrame(out); o = O.p.sort_values(); O.loc[o.index, "p_holm"] = np.minimum(1, np.maximum.accumulate(o.values*np.arange(len(o), 0, -1))); O.to_csv("results/hourly_tests.csv", index=False); print(O.round(3).to_string())
td = days[TEST[0]:TEST[1]]; g = np.where(off[TEST[0]:TEST[1]], "Sunday or holiday", np.where(td.dayofweek == 5, "Saturday", "Working day"))
K = pd.DataFrame([dict(model=m, group=k, days=int((g == k).sum()), mean_kwh=A.sum(1)[g == k].mean(), MAE_daily=np.abs(f.sum(1)-A.sum(1))[g == k].mean(), bias_daily=(f.sum(1)-A.sum(1))[g == k].mean(), MAE_hourly=np.abs(f-A)[g == k].mean()) for m, f in F.items() for k in ("Working day", "Saturday", "Sunday or holiday")]); K.to_csv("results/hourly_by_day.csv", index=False); print(K.round(1).to_string())
pd.DataFrame({"day": np.repeat(td, 24), "hour": np.tile(np.arange(24), 61), "actual": A.ravel(), **{k: f.ravel() for k, f in F.items()}}).round(3).to_csv("results/hourly_predictions.csv", index=False)
json.dump(dict(base=base, settings={k: json.load(open(f"results/hourly/{k}.json")) for k in R}), open("results/hourly_settings.json", "w"), indent=1)
