"""Figures for the paper."""
import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import *
from matplotlib import font_manager as fm; have = {x.name for x in fm.fontManager.ttflist}
plt.rcParams.update({"font.family": [n for n in ("Liberation Serif", "Times New Roman", "DejaVu Serif") if n in have], "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#52606D", "savefig.dpi": 200, "legend.frameon": False})
O, G, L, T, Y = "#D9480F", "#52606D", "#9AA5B1", "#0B7285", "#F08C00"; hz = ["15 min", "1 h", "4 h", "24 h"]; H = [1, 4, 16, 96]
d = load(); day = day_of(d.index); hr = ((d.index-day).total_seconds()/3600-.01).astype(int); hol = day.isin(pd.to_datetime(list(holidays.KR(years=2018).keys())))
f, a = plt.subplots(figsize=(6.5, 3))
for m, c, n, s in ((day.dayofweek < 5, O, "Monday to Friday", "-"), (day.dayofweek == 5, G, "Saturday", "--"), (day.dayofweek == 6, L, "Sunday", "-.")):
    q = d.y[m & ~hol].groupby(hr[m & ~hol]).mean()*4; a.plot(q.index, q, s, color=c, lw=2, label=n)
a.set(xlabel="Hour of day", ylabel="Average power (kW)", xticks=range(0, 24, 2), ylim=0); a.legend(ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.18)); f.tight_layout(); f.savefig("fig/fig1.png"); plt.close(f)
S = pd.read_csv("results/test_scores.csv").set_index(["model", "h"]).MAE
def bars(ax, groups, cols, labels, names, fmt="%.1f", w=None):
    n = len(groups); w = w or .8/n; x = np.arange(len(labels))
    for i, (g, c, k) in enumerate(zip(groups, cols, names)):
        b = ax.bar(x+(i-(n-1)/2)*w, g, w*.94, color=c, label=k); ax.bar_label(b, labels=[(fmt % v).replace("-0", "0").replace("-", "\u2212") if fmt == "%.0f" else fmt % v for v in g], fontsize=9, padding=2)
    ax.set_xticks(x, labels)
f, a = plt.subplots(figsize=(6.5, 3.2)); rule = json.load(open("results/errors.json"))["naive"]; best = [S[rule[str(h)], h] for h in H]      # simple rule chosen on the tuning months
bars(a, [best]+[[S[m, h] for h in H] for m in ("Ridge", "LSTM", "LightGBM (absolute loss)")], [L, Y, T, O], hz, ["Best simple rule", "Ridge", "LSTM", "LightGBM (absolute loss)"]); a.set_ylabel("MAE (kWh per 15 min)"); a.set_xlabel("Forecast horizon"); a.legend(ncol=4, fontsize=9, loc="upper center", bbox_to_anchor=(.5, 1.17), columnspacing=1.2); f.tight_layout(); f.savefig("fig/fig2.png"); plt.close(f)
K = pd.read_csv("results/leakage.csv"); K = K[K.split == "chronological"].set_index(["inputs", "h"])
f, ax = plt.subplots(1, 2, figsize=(6.5, 3))
for a, c, t in zip(ax, ("MAE", "R2"), ("MAE (kWh per 15 min)", "R²")):
    bars(a, [[K.loc[(i, h), c] for h in (1, 96)] for i in ("known at origin", "plus same-time meters")], [G, O], ["15 min", "24 h"], ["Inputs known in advance", "Plus same-time meter readings"], "%.2f" if c == "MAE" else "%.3f"); a.set_ylabel(t); a.set_xlabel("Forecast horizon")
f.legend(*ax[0].get_legend_handles_labels(), ncol=2, loc="upper center"); f.tight_layout(rect=(0, 0, 1, .92)); f.savefig("fig/fig3.png"); plt.close(f)
B = pd.read_csv("results/ablation.csv").set_index(["removed", "h"]).MAE
f, a = plt.subplots(figsize=(6.5, 3.1)); bars(a, [[100*(B[g, h]/B["none", h]-1) for h in H] for g in ("recent load", "calendar", "same time, earlier days", "electrical state")], [O, Y, T, L], hz, ["Recent load", "Calendar", "Past days", "Electrical state"], "%.0f"); a.axhline(0, color=G, lw=.8); a.set_ylim(-6, 28); a.set_ylabel("Increase in MAE (%)"); a.set_xlabel("Forecast horizon"); a.legend(ncol=4, fontsize=9.5, loc="upper center", bbox_to_anchor=(.5, 1.17)); f.tight_layout(); f.savefig("fig/fig4.png"); plt.close(f)
P = pd.read_csv("results/all_predictions.csv", parse_dates=["target_time"]).set_index(["h", "target_time"]).loc[96]; I = pd.read_csv("results/interval_series.csv", parse_dates=["target_time"]); I = I[I.h == 96].set_index("target_time")
w = slice("2018-11-26 00:15", "2018-12-03 00:00"); f, a = plt.subplots(figsize=(6.5, 3.2))
a.fill_between(I[w].index, I[w].lo, I[w].hi, color=O, alpha=.18, lw=0, label="90% interval"); a.plot(P[w].index, P[w].y, color=G, lw=1.1, label="Actual"); a.plot(P[w].index, P[w]["LSTM"], color=O, lw=1.3, label="Forecast, 24 h ahead")
import matplotlib.dates as md; a.xaxis.set_major_locator(md.DayLocator()); a.xaxis.set_major_formatter(md.DateFormatter("%d %b")); a.set_ylabel("Energy (kWh per 15 min)"); a.set_ylim(0); a.legend(ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.17)); f.tight_layout(); f.savefig("fig/fig5.png"); plt.close(f)

Q = pd.read_csv("results/hourly_predictions.csv", parse_dates=["day"]).drop(columns="hour").groupby("day").sum()/1000
f, a = plt.subplots(figsize=(6.5, 3.2)); a.plot(Q.index, Q.actual, color=G, lw=2, label="Actual"); a.plot(Q.index, Q.XGBoost, color=O, lw=1.4, label="XGBoost"); a.plot(Q.index, Q["SARIMA + calendar"], color=T, lw=1.2, ls="--", label="SARIMA + calendar"); a.plot(Q.index, Q.SARIMA, color=Y, lw=1, ls=":", label="SARIMA")
a.xaxis.set_major_locator(md.WeekdayLocator(byweekday=0, interval=2)); a.xaxis.set_major_formatter(md.DateFormatter("%d %b")); a.set_ylabel("Energy (MWh per day)"); a.set_ylim(0); a.set_xlim(Q.index[0]-pd.Timedelta("1D"), Q.index[-1]+pd.Timedelta("1D")); a.legend(ncol=4, fontsize=9.5, loc="upper center", bbox_to_anchor=(.5, 1.17)); f.tight_layout(); f.savefig("fig/fig6.png"); plt.close(f)
