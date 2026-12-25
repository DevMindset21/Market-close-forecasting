# Reproducible Optiver MAE investigation

Run commands from the project root using `venv/bin/python` (Python 3.9.6 in this
workspace). Exact installed versions are in `requirements-lock.txt`; the data
checksum and schema audit are in `../results/mae_research/audit.json`.
`PLAN.md` records the protocol and hypotheses before modeling experiments.
The final measured conclusions are in `REPORT.md`.

## Prediction contract

Predict the stock's next 60-second WAP return minus the synthetic index's next
60-second return, in basis points. Inputs are current auction/order-book fields,
earlier snapshots from the same day, and the complete available stock cross
section at the current timestamp. MAE is an unweighted row mean in those target
units. The [competition overview](https://www.kaggle.com/competitions/optiver-trading-at-the-close/overview)
specifies MAE and sequential time-series inference.

This is future-day prediction for the existing stock universe, so the validation
unit is an entire day. Holding out stock IDs would test a different deployment
task. No features use labels, whole-day statistics, or future snapshots. Price
and size missing values remain missing. Unlabeled snapshots contribute to causal
history and current market statistics, but never to model fitting or MAE.

`features.py` is shared between training and inference. Explicit float32 input
conversion matches training precision. Features sort by stock/day/time; labels
are joined on keys. The streaming adapter restores each input batch's row order,
resets history daily, and rejects duplicate or nonincreasing timestamp batches.
It expects a complete available cross section, not one stock at a time. The
stock-ID representation is explicit after the label join and is restored from
the persisted model schema during inference. Numeric and categorical IDs were
both tested; numeric IDs generalized better on the three development windows.

## Commands

```sh
venv/bin/python research/audit_data.py
venv/bin/python research/reproduce_baseline.py
venv/bin/python research/run_experiments.py --spec research/screen.json --out-root results/reproduced_screen
venv/bin/python research/run_experiments.py --spec research/history_screen.json --out-root results/reproduced_history
venv/bin/python -m unittest discover -s research -p 'test_*.py'
```

Experiment output directories are immutable by default: choose a fresh
`--out-root` when repeating a run. Every successful fit saves parameters, training
dates, seed, iteration count, timings, predictions, and MAE. The global JSONL log
is appended after each completed experiment. A serialization failure during the
initial capacity screen is recorded in `failures.jsonl`; its partial artifacts
were retained, and the experiment was rerun after fixing the logger.

`train_final.py` fits a frozen selection without early stopping or evaluation
labels. `predict.py` feeds CSV rows through the same timestamp-batch interface
used for online inference. The final report supplies their exact artifact paths.

## Existing evaluation issues

- The saved CatBoost final fit called `fold_catboost` with holdout targets. This
  allowed early stopping / best-checkpoint selection on the purported test set.
  The original ensemble script now refits with a development-selected tree count
  and no holdout evaluation set. `reproduce_baseline.py` deliberately recreates
  the historical defect to verify the old numbers, not to select new settings.
- Existing model selection chose winners using holdout scores. The older
  LightGBM/XGBoost blend also selected weights on the first half of its holdout;
  that half cannot remain a test set.
- Existing hyperparameters were selected on the last CV fold, then reported on
  those same CV windows. Those scores are development estimates, not nested-CV
  estimates of the selection procedure's generalization error.
- The example test dates 478–480 occur in train.csv. They provide an interface
  check, not an independent test. No new leaderboard labels are available.
- Dropping unknown targets before feature engineering removed valid history.
  New code retains all snapshots before filtering labels. Exact-time lag checks
  prevent gaps from silently changing a 10/30/60/120-second feature's horizon.
- The existing offline batch feature builder alone is insufficient for live
  inference: calling it independently for each timestamp loses prior lags.
  The new stateful adapter supplies the required history.

Historical results are preserved. The old full-data claim of 5.8537 lacks its
saved tuned configuration and full run log here; it is not a verified comparator
for this investigation. The reproduced QUICK results have exact saved parameters.
