"""Three repeats (seeds 1, 2, 3) of the seed-dependent tabular models with their selected settings, 15-minute data."""
import json, time, warnings; warnings.filterwarnings("ignore")
from common import *
from run_models import MODELS
d = load(); S = pd.read_csv("results/settings.csv").set_index(["model", "h"]).params; out = []
for h in HORIZONS:
    X, y = features(d, h); t, v = train_rows(X.index, TEST_START, h), period(X.index, TEST_START, TEST_END)
    for m in ("Random forest", "XGBoost", "MLP", "LightGBM (squared loss)", "LightGBM (absolute loss)"):
        for s in (1, 2, 3):
            k = MODELS[m][0](**json.loads(S[m, h])); k.set_params(**({"mlpregressor__random_state": s} if m == "MLP" else {"random_state": s}))
            out.append(dict(h=h, model=m, seed=s, **metrics(y[v], k.fit(X[t], y[t]).predict(X[v]).clip(0)))); pd.DataFrame(out).to_csv("results/repeats.csv", index=False)
        print(h, m, [round(o["MAE"], 3) for o in out[-3:]], flush=True)
