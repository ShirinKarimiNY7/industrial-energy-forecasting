# Industrial Energy Demand Forecasting with Machine Learning: A Time-Series Case Study

Forecasting the 15-minute electricity use of a steel plant 15 minutes, 1 hour, 4 hours and 24 hours ahead, using only information that is known when the forecast is made.

Shirin Karimi. MSc course project, Scientific Research Methods and Publication Ethics.

## Main results

Mean absolute error (MAE, kWh per 15 minutes) on November and December 2018. Models were selected on August to October.

| Horizon | Best simple rule | Selected model | MAE | Improvement |
| --- | --- | --- | --- | --- |
| 15 minutes | 5.16 | LightGBM, absolute loss | 3.69 | 28% |
| 1 hour | 11.90 | LightGBM, absolute loss | 5.73 | 52% |
| 4 hours | 12.72 | LSTM | 7.86 | 38% |
| 24 hours | 12.72 | LSTM | 9.20 | 28% |

![MAE by forecast horizon](fig/fig2.png)

- **Leakage:** adding meter readings from the same moment as the target raises the 24-hour R² of a random forest from 0.66 to 0.99. This is not forecasting, because those readings do not exist yet when the forecast is made.
- **Loss function:** one day ahead, the LSTM and LightGBM show no clear difference when both are trained on absolute error.
- **Data quality:** the last reading of each day is stamped 00:00 with the date of the day that has just ended. Sorting by the written date moves 365 readings back by 24 hours.

![Effect of same-time inputs](fig/fig3.png)

## Project structure

| Path | Content |
| --- | --- |
| `code/common.py` | Data loading, 34 inputs, time splits, metrics |
| `code/run_models.py` | Simple rules, Ridge, random forest, XGBoost, LightGBM, MLP |
| `code/run_lstm.py` | Four separate LSTM models, one per horizon |
| `code/run_analysis.py` | Leakage, ablation, time stamps, prediction intervals |
| `code/run_tests.py` | Scores, model selection, block bootstrap, Holm correction |
| `code/figures.py` | Five figures |
| `code/test_no_leakage.py` | 28 automatic checks |
| `data/` | The dataset |
| `results/` | Predictions, scores and selected settings |

## How to run

Tested with Python 3.13 on Ubuntu 24.04 (2 CPU cores, 8 GB memory, no GPU). `requirements.txt` also covers Windows and Macs with Apple silicon, but the code has not been run on them. The complete set takes about 32 minutes with the first two scripts in parallel. Run every command from the main folder of the repository.

```bash
pip install -r requirements.txt
python code/run_models.py
python code/run_lstm.py
python code/run_analysis.py
python code/run_tests.py
python code/figures.py
python -m pytest code/test_no_leakage.py -q
```

The results are already saved in `results/`, so the last three commands also work without training the models again.

## How time leakage is prevented

- Every input is known at the time of the forecast.
- Training ends one horizon before the first forecast target. For the 24-hour horizon, training for the test ends at 00:15 on 31 October.
- Every scaler is fitted on the training rows of its own split.
- The test period holds 61 complete days (5,856 intervals).

Random seeds: 42 for the tabular models, bootstrap and shuffled split; 0 for tuning the LSTM; 1, 2 and 3 for its final runs.

## Limitations

One plant, one year of data and a two-month test. The search for model settings was small and not equal for all methods. The analysis was corrected and repeated once after a review, so test results had been seen before the final run.

## Data

Steel Industry Energy Consumption, UCI Machine Learning Repository, by Sathishkumar V E, Changsun Shin and Yongyun Cho. [doi:10.24432/C52G8C](https://doi.org/10.24432/C52G8C). Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The file is included without changes. It was downloaded from a [public GitHub copy](https://github.com/Hokfu/Energy-Consumption-Model).

## Use of AI

An AI assistant (Claude, Anthropic) was used to write and run the code and to draft the text. The author is responsible for the content.
