# Industrial Energy Demand Forecasting with Machine Learning: A Time-Series Case Study

Forecasting the electricity use of a steel plant from 15 minutes to 24 hours ahead, and as hourly and daily totals, using only information that is known when the forecast is made.

Shirin Karimi. MSc course project, Scientific Research Methods and Publication Ethics.

## Main results

### 15-minute data

Mean absolute error (MAE, kWh per 15 minutes) on November and December 2018. Models were selected on August to October.

| Horizon | Best simple rule | Selected model | MAE | Improvement |
| --- | --- | --- | --- | --- |
| 15 minutes | 5.16 | LightGBM, absolute loss | 3.69 | 28% |
| 1 hour | 11.90 | LightGBM, absolute loss | 5.73 | 52% |
| 4 hours | 12.72 | LSTM | 7.86 | 38% |
| 24 hours | 12.72 | LSTM | 9.27 | 27% |

![MAE by forecast horizon](fig/fig2.png)

- **Leakage:** adding five meter readings from the same moment as the target raises the 24-hour R² of a random forest from 0.66 to 0.99. Those readings do not exist yet when the forecast is made. In 34,993 of 35,040 rows, the recorded CO₂ value equals 0.0004585 × `Usage_kWh`, rounded to two decimals. The factor is the best of 400 candidates. It describes this file and is not a verified emission factor, because the file and the UCI page give different units. Reactive energy and power factor give back the energy use with a mean absolute error of 0.04 kWh (`results/column_relations.json`).
- **Loss function:** one day ahead, the LSTM and LightGBM show no clear difference when both are trained on absolute error.
- **Data quality:** the last reading of each day is stamped 00:00 with the date of the day that has just ended. Sorting by the written date moves 365 readings back by 24 hours.
- **Warnings (exploratory):** a crossing is a rise from below 50 kWh to at least 50 kWh in the next 15-minute interval (example limit). LightGBM with absolute loss detected 114 of 206 crossings and raised 30 false alarms. The random forest detected 133 and raised 45. The better choice depends on the costs of missed crossings and false alarms, which are unknown (`results/alarm_check.csv`).

![Effect of same-time inputs](fig/fig3.png)

### Hourly and daily demand

Rolling-window test on the same two months. Forecasts are made at 00:00 for the next 24 hours, and the daily value is their sum. Models are refitted every seven days on the previous 230 days.

| Method | Hourly MAE | Hourly RMSE | Hourly sMAPE | Daily MAE | Daily RMSE | Daily sMAPE |
| --- | --- | --- | --- | --- | --- | --- |
| Same hour yesterday | 54.1 | 100.7 | 44.7% | 978 | 1,337 | 52.8% |
| Same hour last week | 48.2 | 91.5 | 36.7% | 855 | 1,140 | 43.5% |
| SARIMA | 49.6 | 84.0 | 43.9% | 1,000 | 1,232 | 51.1% |
| SARIMA with calendar | 37.6 | 66.3 | 41.4% | 665 | 830 | 40.2% |
| XGBoost | 33.8 | 66.4 | 32.7% | 631 | 829 | 36.8% |
| LightGBM | 33.3 | 66.1 | 32.9% | 612 | 814 | 36.1% |
| LSTM | 33.7 | 68.3 | 30.4% | 642 | 851 | 34.9% |

MAE and RMSE are in kWh per hour or per day. All hourly models were tuned on hourly MAE. XGBoost and the LSTM are clearly better than plain SARIMA, but not clearly better than SARIMA with calendar effects. The hypotheses are in [`code/HYPOTHESES.md`](code/HYPOTHESES.md).

![Daily demand and forecasts](fig/fig6.png)

## Project structure

| Path | Content |
| --- | --- |
| `code/common.py` | Data loading, 34 inputs, time splits, metrics |
| `code/run_models.py` | Simple rules, Ridge, random forest, XGBoost, LightGBM, MLP |
| `code/run_lstm.py` | Four separate LSTM models, one per horizon |
| `code/run_analysis.py` | Leakage, ablation, time stamps, prediction intervals |
| `code/run_tests.py` | Scores, model selection, block bootstrap, Holm correction |
| `code/HYPOTHESES.md` | Hypotheses for the hourly and daily test |
| `code/run_hourly.py` | Hourly and daily test: SARIMA, XGBoost, LightGBM, LSTM |
| `code/run_hourly_eval.py` | Scores and tests for the hourly and daily results |
| `code/run_repeats.py` | Three repeats of the 15-minute tabular models |
| `code/figures.py` | Six figures |
| `code/test_no_leakage.py` | 31 automatic checks |
| `data/` | The dataset |
| `results/` | Predictions, scores and selected settings |

## How to run

Tested with Python 3.13 on Ubuntu 24.04 (2 CPU cores, 8 GB memory, no GPU). `requirements.txt` also covers Windows and Macs with Apple silicon, but the code has not been run on them. The 15-minute experiments take about 32 minutes with the first two scripts in parallel. The hourly experiments and the repeats take about one more hour. Run every command from the main folder of the repository.

```bash
pip install -r requirements.txt
python code/run_models.py
python code/run_lstm.py
python code/run_analysis.py
python code/run_tests.py
python code/run_repeats.py
python code/run_hourly.py sarima
python code/run_hourly.py ml
python code/run_hourly.py lstm
python code/run_hourly_eval.py
python code/figures.py
python -m pytest code/test_no_leakage.py -q
```

The results are already saved in `results/`, so `run_tests.py`, `run_hourly_eval.py`, `figures.py` and the tests also work without training the models again.

## How time leakage is prevented

- Every input is known at the time of the forecast.
- Training ends one horizon before the first forecast target. For the 24-hour horizon, training for the test ends at 00:15 on 31 October.
- Settings, epochs, models and simple rules are chosen only from outcomes known at that same moment.
- Every scaler is fitted on the training rows of its own split.
- The test period holds 61 complete days (5,856 intervals).

Negative point forecasts are set to zero before validation and test scoring, and before the runs of a model are averaged. This mainly changes Ridge: without it, the 4-hour MAE would be 13.12 instead of 11.96 kWh.

Random seeds: 42 for the tabular models, bootstrap and shuffled split; 0 for tuning the LSTM and the hourly models; 1, 2 and 3 for their final runs and for the repeats.

## Corrections

- **First review:** a missing time gap, a scaling step that included validation months, and crossing prediction intervals were corrected, and everything was run again. Every test MAE changed by less than 6% (`results/first_correction.csv`, a saved record of the earlier version that no script rewrites).
- **Second review (30 December 2026):** the October validation error still included outcomes measured after the first test forecast had been issued (3, 15 and 95 readings at 1, 4 and 24 hours). `folds()` in `code/common.py` now leaves them out for all models and simple rules, and everything was tuned and trained again. Only the 24-hour LSTM changed: 15 epochs instead of 13, test MAE 9.27 instead of 9.20. The time-stamp comparison now uses the same readings in both versions, and the interval correction uses the exact rank.

## Limitations

One plant, one year of data and a two-month test. The search for model settings was small and not equal for all methods. The test months had been seen before the final run, and the hourly test uses the same two months. A new period or another plant should confirm the results.

## Data

Steel Industry Energy Consumption, UCI Machine Learning Repository, by Sathishkumar V E, Changsun Shin and Yongyun Cho. [doi:10.24432/C52G8C](https://doi.org/10.24432/C52G8C). Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The file is included without changes. It was downloaded on 27 December 2026 from a [public GitHub copy](https://github.com/Hokfu/Energy-Consumption-Model). SHA-256: `22b56aec08df4d0d2a4e18203e86c680b414c7aa46b3bbde5030e9db625f51cb`. The dataset page gives no version number.

## Use of AI

Claude (Anthropic) was used to plan the experiments, to write and run the code and to draft the text. ChatGPT (OpenAI) was used to review the code, the numbers and the sources, and to suggest corrections and exploratory checks. The author is responsible for the content.
