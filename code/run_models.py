"""All tabular models. Settings are chosen on August-October (expanding window), then scored on November-December."""
import json, time, itertools, warnings; warnings.filterwarnings("ignore")
import lightgbm as lgb
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from xgboost import XGBRegressor
from common import *
G = lambda **k: [dict(zip(k, v)) for v in itertools.product(*k.values())]
def lgbm(obj): return lambda **p: lgb.LGBMRegressor(objective=obj, learning_rate=.04, subsample=.8, subsample_freq=1, colsample_bytree=.6, min_child_samples=20, random_state=SEED, n_jobs=2, verbose=-1, **p)
LG = G(num_leaves=[31, 127], n_estimators=[150, 400])
MODELS = {   # every scaler sits inside its pipeline, so it is fitted on the training rows of each split only
 "Ridge": (lambda **p: make_pipeline(StandardScaler(), Ridge(**p)), G(alpha=[1, 100, 1000])),
 "Random forest": (lambda **p: RandomForestRegressor(n_estimators=200, max_features=.33, n_jobs=2, random_state=SEED, **p), G(min_samples_leaf=[5, 20, 50])),
 "XGBoost": (lambda **p: XGBRegressor(learning_rate=.04, subsample=.8, colsample_bytree=.6, min_child_weight=20, n_jobs=2, random_state=SEED, tree_method="hist", **p), G(max_depth=[4, 7], n_estimators=[150, 400])),
 "MLP": (lambda **p: make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=15, learning_rate_init=1e-3, batch_size=256, random_state=SEED, **p)), G(alpha=[1e-3, 1.0, 10.0])),
 "LightGBM (squared loss)": (lgbm("l2"), LG), "LightGBM (absolute loss)": (lgbm("l1"), LG),
}
NAIVE = {"Persistence": lambda h: h, "Seasonal naive (day)": lambda h: 96, "Seasonal naive (week)": lambda h: 672}
if __name__ == "__main__":
    d = load(); preds, cv, chosen = [], [], []
    for h in HORIZONS:
        X, y = features(d, h); tr = train_rows(X.index, TEST_START, h); te = period(X.index, TEST_START, TEST_END)
        out = pd.DataFrame({"h": h, "y": y[te]})
        for n, l in NAIVE.items():
            s = d.y.shift(l(h)); out[n] = s[out.index]
            for a, b in folds(h):
                v = period(X.index, a, b); cv.append(dict(h=h, model=n, params="{}", fold=str(a)[:7], **metrics(y[v], s[X.index[v]])))
        for name, (mk, grid) in MODELS.items():
            t0 = time.time(); sc = []
            for p in grid:
                f = []
                for a, b in folds(h):
                    t, v = train_rows(X.index, a, h), period(X.index, a, b)
                    m = metrics(y[v], mk(**p).fit(X[t], y[t]).predict(X[v]).clip(0)); f.append(m["MAE"])
                    cv.append(dict(h=h, model=name, params=json.dumps(p), fold=str(a)[:7], **m))
                sc.append(np.mean(f))
            best = grid[int(np.argmin(sc))]; out[name] = mk(**best).fit(X[tr], y[tr]).predict(X[te]).clip(0)
            chosen.append(dict(h=h, model=name, params=json.dumps(best), tuning_MAE=min(sc), grid_size=len(grid)))
            print(h, name, best, round(min(sc), 3), round(metrics(y[te], out[name])["MAE"], 3), round(time.time()-t0), "s", flush=True)
        preds.append(out)
        pd.concat(preds).to_csv("results/predictions.csv", index_label="target_time"); pd.DataFrame(cv).to_csv("results/cv.csv", index=False); pd.DataFrame(chosen).to_csv("results/settings.csv", index=False)
