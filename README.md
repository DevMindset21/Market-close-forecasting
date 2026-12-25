# Predicting Nasdaq Closing Price Movements

The objective is to create a predictive model that forecasts closing price movements for a diverse range of Nasdaq-listed stocks using information from the order book and closing auction. The target is each stock's 60-second WAP return relative to a synthetic index.

## Dataset

The project uses the [Optiver Trading at the Close competition data](https://www.kaggle.com/competitions/optiver-trading-at-the-close/data). The training set contains **5,237,980 snapshots** from **200 Nasdaq-listed stocks** across **481 trading dates** (date IDs 0–480). Snapshots are recorded every 10 seconds during the final 10 minutes of trading.

| Attribute | Description |
|---|---|
| `stock_id` | Unique identifier for a stock. A stock may be absent from some time buckets. |
| `date_id` | Sequential identifier for a trading date, consistent across stocks. |
| `seconds_in_bucket` | Seconds elapsed since the start of the closing-auction window. |
| `time_id` | Identifier for a time bucket shared by stock rows observed at that timestamp. |
| `row_id` | Row identifier used to align predictions with the competition submission format. |
| `imbalance_size` | Dollar amount of unmatched auction interest at the reference price. |
| `imbalance_buy_sell_flag` | Direction of auction imbalance: `1` buy-side, `-1` sell-side, `0` no imbalance. |
| `reference_price` | Price chosen to maximize paired shares, then minimize imbalance, then minimize distance from the bid/ask midpoint. It is bounded by the best bid and ask. |
| `matched_size` | Dollar amount that can be matched at the reference price. |
| `far_price` | Indicative crossing price that maximizes matched shares using auction interest only. |
| `near_price` | Indicative crossing price that maximizes matched shares using auction and continuous-market interest. |
| `bid_price`, `ask_price` | Prices at the most competitive buy and sell levels in the continuous order book. |
| `bid_size`, `ask_size` | Dollar notional available at the most competitive buy and sell levels. |
| `wap` | Weighted average price derived from the best bid/ask prices and sizes in the continuous order book. |
| `target` | Training label: the stock's future 60-second WAP return minus the synthetic index's return, in basis points. |

## Methods

### Tabular forecasting pipeline

`Code/Optiver_Trading_Competition.py` loads the 5.24M snapshots with compact data types and removes rows without labels. It builds 32 causal microstructure features from current and backward-looking information, including imbalance and size ratios, spreads, pairwise price relationships, auction phase, and short lags and momentum. Together with the raw inputs, this gives a 45-feature baseline.

The pipeline evaluates chronological expanding windows and a later-date holdout. It includes zero and median predictors, Ridge, LightGBM, and XGBoost. Optuna tunes LightGBM on a development fold; selected settings are refit on development data before holdout evaluation.

### Sequence modeling and ensembling

`Code/Optiver_DL_Ensemble.py` uses the same forecasting target and tabular features. It adds CatBoost and two sequence models: a GRU and a causal temporal Transformer. Each neural model reads 12 snapshots (120 seconds) with 15 scaled features per snapshot. Neural configurations are selected on expanding validation folds, and out-of-fold predictions determine the ensemble weights.

## Results

MAE is reported in the target's original basis-point units. Results below come from separate evaluation setups, so compare scores only within the stated date windows.

| Pipeline | Evaluation | MAE | Details |
|---|---|---:|---|
| Tabular LightGBM | Chronological CV | 6.31 | Mean across three development windows, date IDs 289–360. |
| Tabular LightGBM | Zero-prediction holdout baseline | 5.962 | Date IDs 433–480. |
| Tabular LightGBM | 45-feature holdout control | 5.859 | Numeric `stock_id`, date IDs 433–480; 1.7% lower MAE than zero predictions. |
| Tabular LightGBM + Optuna | Best tuning fold | 6.077 | Best of 15 trials on date IDs 379–432. |
| Tabular LightGBM + Optuna | Untouched holdout | 5.854 | Date IDs 433–480; 1.82% lower MAE than zero predictions. |
| Sequence / ensemble pipeline | Out-of-fold ensemble | 5.6904 | Quick mode, latest 120 dates; ensemble weights 90% CatBoost and 10% LightGBM. |
| Sequence / ensemble pipeline | Holdout ensemble | 5.8797 | Quick mode, date IDs 457–480. |

The 45-feature control and 15-trial Optuna results use different `stock_id` encodings and training settings. The sequence pipeline quick-mode scores use a different date window from the tabular holdout.

## Setup

Install dependencies with `pip install -r requirements.txt`. Download the Optiver competition data separately and place it in the data directory configured by the scripts.

Run either pipeline from the project root:

```sh
python Code/Optiver_Trading_Competition.py
python Code/Optiver_DL_Ensemble.py
```
