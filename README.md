# Market Microstructure Forecasting

Machine-learning experiments for predicting 60-second stock WAP returns relative to a synthetic index from closing-auction and order-book snapshots.

## Methods

### Tabular pipeline

`Code/Optiver_Trading_Competition.py` loads the 5.24M snapshots with compact data types and drops rows without labels. It builds 32 causal microstructure features from current and backward-looking information, including imbalance and size ratios, spreads, pairwise price relationships, auction phase, and short lags and momentum. Together with the raw inputs, this gives the 45-feature baseline.

The script compares zero and median predictions, Ridge, LightGBM, and XGBoost using chronological expanding-window validation. It tunes LightGBM with Optuna on a development validation fold and evaluates refit models on later dates. The 15-trial result below uses this feature and tuning setup, with an untouched 48-day holdout.

### Sequence models and ensembles

`Code/Optiver_DL_Ensemble.py` reuses the tabular features and adds CatBoost, a GRU, and a causal temporal Transformer. The neural models read each stock’s history as a 12-step sequence covering 120 seconds, using 15 scaled features per step. The script selects neural configurations on expanding validation folds, combines out-of-fold predictions to select blend weights, then evaluates on later dates.

The ensemble results below are from **quick mode**: the most recent 120 days, split into 96 development days and a 24-day holdout (date IDs 457–480). They are not directly comparable with the 48-day holdout results above.

## Results

MAE is measured in the target’s original basis-point units.

### Tabular pipeline

| Evaluation | Model and setup | Date IDs | MAE | Comparison |
|---|---|---:|---:|---|
| Chronological validation | 45-feature reference LightGBM, mean across 3 windows | 289–360 | **6.31** | Development score |
| Holdout control | 45-feature LightGBM, numeric `stock_id` | 433–480 | **5.859** | Zero baseline 5.962; **1.7% lower** |
| Optuna tuning fold | LightGBM, 15 trials; best trial | 379–432 | **6.077** | Best tuning-fold score |
| Optuna holdout | Selected LightGBM refit on development data | 433–480 | **5.854** | Zero baseline 5.962; **1.82% lower** |

The 45-feature holdout control and Optuna model use different stock-ID encodings and training settings, so they are separate model results.

### Quick-mode sequence and ensemble results

| Model | CV MAE | 24-day holdout MAE |
|---|---:|---:|
| Zero prediction | 5.7938 | 5.9786 |
| Reference LightGBM | 5.7091 | 5.8987 |
| CatBoost | 5.6906 | **5.8807** |
| GRU | 5.7042 | 5.9096 |
| Temporal Transformer | 5.7035 | 5.9030 |
| Four-model blend | **5.6849** | 5.8827 |
| CatBoost + LightGBM blend (90/10) | 5.6904 | **5.8797** |

CatBoost was the best single model in the first quick run. The 90/10 blend edged it by 0.001 MAE in the second quick run, a small difference on this 24-day holdout.

## Setup

Install dependencies with `pip install -r requirements.txt`. Download the Optiver competition data separately and place it in the data directory configured by the scripts.

Run either pipeline from the project root:

```sh
python Code/Optiver_Trading_Competition.py
python Code/Optiver_DL_Ensemble.py
```
