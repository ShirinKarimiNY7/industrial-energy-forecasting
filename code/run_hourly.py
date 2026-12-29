"""Hourly and daily demand with a rolling-window test (see HYPOTHESES.md).
At 00:00 of every test day the 24 hourly values of that day are forecast; their sum is the daily forecast.
Models are refitted every 7 days on the previous 230 days. Settings are chosen the same way on September and October.
Usage: python code/run_hourly.py sarima | ml | lstm     (three parts, can run in parallel)"""
import sys, os, json, time, warnings; warnings.filterwarnings("ignore"); os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
from common import *
WINDOW, REFIT = 230, 7; D0 = pd.Timestamp("2018-01-01"); num = lambda s: (pd.Timestamp(s) - D0).days
VAL, TEST = (num("2018-09-01"), num("2018-11-01")), (num("2018-11-01"), 365); SEEDS = (1, 2, 3)
Y = load().y.values.reshape(365, 96).reshape(365, 24, 4).sum(2)              # kWh per hour, day x hour
days = pd.date_range(D0, periods=365); HOL = set(pd.to_datetime(list(holidays.KR(years=[2017, 2018, 2019]).keys())))
off = np.array([(x in HOL) or x.dayofweek == 6 for x in days]); y1 = Y.ravel()
blocks = lambda se: [(a, min(a + REFIT, se[1])) for a in range(se[0], se[1], REFIT)]
mae = lambda F, se: np.abs(F - Y[se[0]:se[1]]).mean()

def rows(o):
    """Inputs for the 24 hours after origin o (o = index of the first target hour). Nothing at or after o is used."""
    t = np.arange(o, o + 24); dd, hh = t // 24, t % 24; day = [D0 + pd.Timedelta(days=int(x)) for x in dd]; c = []
    for k in (1, 2, 3): c += [np.sin(2*np.pi*k*hh/24), np.cos(2*np.pi*k*hh/24)]
    c += [hh] + [np.array([x.dayofweek == w for x in day], float) for w in range(7)]
    isoff = lambda x: float((x in HOL) or x.dayofweek == 6)
    c += [np.array([float(x in HOL) for x in day]), np.array([isoff(x - pd.Timedelta("1D")) for x in day]), np.array([float((x - pd.Timedelta("7D")) in HOL) for x in day])]
    c += [y1[t-24], y1[t-48], y1[t-168], np.mean([y1[t-24*k] for k in range(1, 8)], 0)]
    c += [np.full(24, v) for v in (y1[o-1], y1[o-3:o].mean(), y1[o-24:o].mean(), y1[o-24:o].std(), y1[o-168:o].mean())] + [np.arange(24)]
    return np.column_stack(c).astype("float32")

def roll(se, make, predict):
    F = np.zeros((se[1]-se[0], 24))
    for a, b in blocks(se):
        m = make(a)
        for q in range(a, b): F[q-se[0]] = np.clip(predict(m, q), 0, None)
    return F

def save(name, F, extra):
    os.makedirs("results/hourly", exist_ok=True); np.save(f"results/hourly/{name}.npy", F); json.dump(extra, open(f"results/hourly/{name}.json", "w")); print(name, extra, round(mae(F, TEST), 3), flush=True)

hh = np.tile(np.arange(24), 365); dd = np.repeat(np.arange(365), 24); work = (hh >= 8) & (hh < 21); sat = np.array([x.dayofweek == 5 for x in days]) & ~off
EX = np.column_stack([work & sat[dd], work & off[dd], ~work & off[dd]]).astype(float)       # Saturday and day-off effects, known in advance
def sarima_block(a, b, order, ex):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    warnings.filterwarnings("ignore"); i = slice((a-WINDOW)*24, a*24); P = []
    r = SARIMAX(y1[i], exog=EX[i] if ex else None, order=order[0], seasonal_order=(*order[1], 24), concentrate_scale=True).fit(disp=0, maxiter=200, method="lbfgs"); ok = bool(r.mle_retvals["converged"])
    for q in range(a, b):
        j = slice(q*24, q*24+24); P.append(np.clip(r.forecast(24, exog=EX[j] if ex else None), 0, None))
        if q < b-1: r = r.append(y1[j], exog=EX[j] if ex else None, refit=False)
    return np.array(P), ok
def sarima():
    from joblib import Parallel, delayed
    O = (((1, 0, 0), (0, 1, 1)), ((2, 0, 1), (0, 1, 1)), ((2, 0, 1), (1, 1, 1)))
    def run(se, o, ex):
        r = Parallel(n_jobs=2)(delayed(sarima_block)(a, b, o, ex) for a, b in blocks(se)); return np.vstack([x[0] for x in r]), sum(x[1] for x in r)
    for name, ex in (("SARIMA", False), ("SARIMA + calendar", True)):
        sc, cv = {}, {}
        for o in O:
            t = time.time(); f, c = run(VAL, o, ex); sc[str(o)] = mae(f, VAL); cv[str(o)] = c; print(name, o, round(sc[str(o)], 3), "converged", c, "of", len(blocks(VAL)), round(time.time()-t), "s", flush=True)
        best = min(sc, key=sc.get); f, c = run(TEST, eval(best), ex); save(name, f, dict(setting=best, tuning_MAE=sc[best], all=sc, converged_test=c))

def ml():
    import lightgbm as lgb; from xgboost import XGBRegressor
    R = {q: rows(q*24) for q in range(7, 365)}
    X = lambda a, b: np.vstack([R[q] for q in range(a, b)])
    XG = lambda s, d, n: XGBRegressor(objective="reg:absoluteerror", max_depth=d, n_estimators=n, learning_rate=.04, subsample=.8, colsample_bytree=.6, min_child_weight=5, n_jobs=1, random_state=s, tree_method="hist")
    LG = lambda s, l, n: lgb.LGBMRegressor(objective="l1", num_leaves=l, n_estimators=n, learning_rate=.04, subsample=.8, subsample_freq=1, colsample_bytree=.6, min_child_samples=20, random_state=s, n_jobs=1, verbose=-1)
    for name, mk, grid in (("XGBoost", XG, [(4, 150), (4, 400), (7, 150), (7, 400)]), ("LightGBM", LG, [(15, 150), (15, 400), (31, 150), (31, 400)])):
        go = lambda se, s, g: roll(se, lambda a: mk(s, *g).fit(X(a-WINDOW, a), Y[a-WINDOW:a].ravel()), lambda m, q: m.predict(R[q]))
        sc = {str(g): mae(go(VAL, 0, g), VAL) for g in grid}; best = min(sc, key=sc.get); F = [go(TEST, s, eval(best)) for s in SEEDS]
        np.save(f"results/hourly/{name}.npy", np.stack(F)); json.dump(dict(setting=best, tuning_MAE=sc[best], all=sc, seeds=[mae(f, TEST) for f in F]), open(f"results/hourly/{name}.json", "w")); print(name, best, sc, [round(mae(f, TEST), 3) for f in F], flush=True)

def lstm():
    import tensorflow as tf; from tensorflow.keras import layers as L
    MAXE = 25; C = {o: rows(o) for o in range(168, 8760-23) if o % 3 == 0}
    def data(a):
        org = [o for o in C if (a-WINDOW)*24 <= o and o + 24 <= a*24]; tr = y1[(a-WINDOW)*24-168 if a-WINDOW >= 7 else 0:a*24]; mu, sd = tr.mean(), tr.std()
        S = lambda O: ((np.stack([y1[o-168:o] for o in O])-mu)/sd)[..., None].astype("float32"); A = np.stack([C[o] for o in org]); m, s = A.mean((0, 1)), A.std((0, 1)); s[s == 0] = 1
        return [S(org), (A-m)/s], ((np.stack([y1[o:o+24] for o in org])-mu)/sd).astype("float32"), lambda O: [S(O), (np.stack([C[o] for o in O])-m)/s], lambda p: np.clip(p[..., 0]*sd+mu, 0, None)
    def fit(a, b, ep, seed, curve):
        tf.keras.utils.set_random_seed(seed); A, ya, f, inv = data(a); B = f([q*24 for q in range(a, b)]); k = A[1].shape[2]
        s = L.Input((168, 1)); c = L.Input((24, k)); z = L.RepeatVector(24)(L.LSTM(32)(s)); z = L.Concatenate()([z, L.Dense(32, "relu")(c)]); z = L.Dropout(.2)(z); z = L.Dense(32, "relu")(z)
        m = tf.keras.Model([s, c], L.Dense(1)(z)); m.compile(tf.keras.optimizers.Adam(2e-3), "mae"); e = []
        cb = [tf.keras.callbacks.LambdaCallback(on_epoch_end=lambda i, l: e.append(np.abs(Y[a:b]-inv(m.predict_on_batch(B))).sum()))] if curve else []
        m.fit(A, ya[..., None], epochs=ep, batch_size=64, verbose=0, callbacks=cb); p = inv(m.predict_on_batch(B)); tf.keras.backend.clear_session(); return e, p
    t = time.time(); E = np.sum([fit(a, b, MAXE, 0, True)[0] for a, b in blocks(VAL)], 0)/((VAL[1]-VAL[0])*24); ep = int(E.argmin())+1; print("epochs", ep, E.round(2), round(time.time()-t), "s", flush=True)
    F = np.stack([np.vstack([fit(a, b, ep, s, False)[1] for a, b in blocks(TEST)]) for s in SEEDS]); np.save("results/hourly/LSTM.npy", F)
    json.dump(dict(setting=f"{ep} epochs", tuning_MAE=float(E.min()), seeds=[mae(f, TEST) for f in F]), open("results/hourly/LSTM.json", "w")); print("LSTM", [round(mae(f, TEST), 3) for f in F], round(time.time()-t), "s", flush=True)

if __name__ == "__main__":
    os.makedirs("results/hourly", exist_ok=True); dict(sarima=sarima, ml=ml, lstm=lstm)[sys.argv[1]]()
