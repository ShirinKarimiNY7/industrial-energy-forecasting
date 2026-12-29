# Hypotheses for the hourly and daily experiment

Written before `code/run_hourly.py` was run for the first time (29 December 2026).

- H1. XGBoost and the LSTM have a lower mean absolute error (MAE) than SARIMA and the best simple rule, for hourly and for daily demand.
- H2. XGBoost and the LSTM, both trained on absolute error, show no clear difference (the 95% confidence interval includes zero).
- H3. The relative error (WAPE) is lower for daily totals than for hourly values, because errors within a day partly cancel.

Decision rule: paired moving-block bootstrap over days, 7-day blocks, 95% confidence interval, Holm correction.
