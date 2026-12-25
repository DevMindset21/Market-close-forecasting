# Optiver Trading at the Close

Machine-learning experiments for predicting 60-second stock WAP returns relative to a synthetic index from closing-auction and order-book snapshots.

## Project files

- `Optiver_Trading_Competition.py` contains the LightGBM, XGBoost, and feature-engineering pipeline.
- `Optiver_DL_Ensemble.py` contains the neural-network and ensemble experiments.
- `research/` contains the reproducible validation, feature, and inference code and experiment specifications.

## Results

The training file contains **5,237,980 order-book snapshots**. The target is the stock's 60-second WAP return relative to a synthetic index. Feature construction adds 32 causal microstructure features to the raw inputs, giving 45 inputs in the baseline model. MAE is in the target's original basis-point units.

| Evaluation | Model and setup | Date IDs | MAE | Comparison |
|---|---|---:|---:|---|
| Chronological validation | 45-feature reference LightGBM, averaged across 3 windows | 289–360 | **6.31** | Development score |
| Holdout | 45-feature LightGBM, numeric `stock_id` | 433–480 | **5.859** | Zero baseline: 5.962 (**1.7% lower**) |
| Optuna tuning fold | LightGBM, 15 trials; best trial | 379–432 | **6.077** | Best tuning-fold score |
| Optuna holdout | Refit selected LightGBM model | 433–480 | **5.854** | Zero baseline: 5.962 (**1.82% lower**) |

The 45-feature control and Optuna model use different stock-ID encodings and training settings, so their holdout scores describe separate models.

## Setup

Install the dependencies with `pip install -r requirements.txt`. Download the Optiver competition data separately and place it in `optiver-trading-at-the-close/`.

Run the main pipeline from the project root with:

```sh
python Optiver_Trading_Competition.py
```

The research scripts and validation protocol are documented in [`research/README.md`](research/README.md).
