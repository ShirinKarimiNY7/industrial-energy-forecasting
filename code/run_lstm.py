"""Four separately trained LSTM models, one per horizon.
Each reads the last 24 hours as a sequence and also receives the 34 tabular inputs. The number of epochs is chosen on the
same three folds as the other models; the final forecast is the mean of three seeds."""
import os; os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import time, tensorflow as tf
from tensorflow.keras import layers as L
from common import *
COLS = ["y", "q_lag", "q_lead", "pf_lag", "pf_lead"]; MAX_EPOCHS = 20; SEEDS = (1, 2, 3)
d = load(); pos = pd.Series(np.arange(len(d)), d.index)
def build(k):
    s = L.Input((96, len(COLS))); c = L.Input((k,))
    z = L.Concatenate()([L.LSTM(32)(s), L.Dense(32, "relu")(c)]); z = L.Dropout(.2)(z); z = L.Dense(32, "relu")(z)
    m = tf.keras.Model([s, c], L.Dense(1)(z)); m.compile(tf.keras.optimizers.Adam(1e-3), "mae"); return m
def data(h, start, end):
    """Training and evaluation arrays; every mean and standard deviation comes from the training rows of this split."""
    X, y = features(d, h); t, v = train_rows(X.index, start, h), period(X.index, start, end)
    mu, sd = seq_stats(d, COLS, X.index[t][-1]); S = ((d[COLS]-mu)/sd).values.astype("float32")
    W = np.lib.stride_tricks.sliding_window_view(S, 96, axis=0).transpose(0, 2, 1)       # W[i] ends at row i + 95
    a, b = X[t].mean(), X[t].std().replace(0, 1); ym, ys = y[t].mean(), y[t].std()
    f = lambda m: [W[pos[X.index[m]].values - h - 95], ((X[m]-a)/b).values.astype("float32")]   # sequence ends at the origin
    return f(t), ((y[t]-ym)/ys).values.astype("float32"), f(v), y[v], lambda p: (p[:, 0]*ys+ym).clip(0)
def fit(h, start, end, epochs, seed, curve):
    tf.keras.utils.set_random_seed(seed); A, ya, B, yb, inv = data(h, start, end); m = build(A[1].shape[1]); c = []
    cb = [tf.keras.callbacks.LambdaCallback(on_epoch_end=lambda e, l: c.append(np.abs(yb.values-inv(m.predict_on_batch(B))).mean()))] if curve else []
    m.fit(A, ya, epochs=epochs, batch_size=256, verbose=0, callbacks=cb); r = pd.Series(inv(m.predict(B, batch_size=2048, verbose=0)), yb.index)
    tf.keras.backend.clear_session(); return c, r, yb
if __name__ == "__main__":
    out, info, curves = [], [], []
    for h in HORIZONS:
        t0 = time.time(); C = np.array([fit(h, a, b, MAX_EPOCHS, 0, True)[0] for a, b in folds(h)]); k = int(C.mean(0).argmin())+1
        curves += [dict(h=h, fold=str(FOLDS[i][0])[:7], epoch=e+1, MAE=C[i, e]) for i in range(3) for e in range(MAX_EPOCHS)]
        R = [fit(h, TEST_START, TEST_END, k, s, False) for s in SEEDS]; y = R[0][2]; per = [metrics(y, r[1])["MAE"] for r in R]; avg = sum(r[1] for r in R)/len(R)
        info.append(dict(h=h, epochs=k, tuning_MAE=C.mean(0).min(), **{f"seed{s}": p for s, p in zip(SEEDS, per)}, test_MAE=metrics(y, avg)["MAE"]))
        print(info[-1], round(time.time()-t0), "s", flush=True); out.append(pd.DataFrame({"h": h, "LSTM": avg}))
        pd.concat(out).to_csv("results/lstm.csv", index_label="target_time"); pd.DataFrame(info).to_csv("results/lstm_settings.csv", index=False); pd.DataFrame(curves).to_csv("results/lstm_curves.csv", index=False)
