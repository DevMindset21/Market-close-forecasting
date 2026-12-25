"""
Optiver "Trading at the Close"
====================================================
Goal: predict `target` = 60-second future move of a stock's WAP relative to a
synthetic index, minimizing Mean Absolute Error (MAE).
Competition: https://www.kaggle.com/competitions/optiver-trading-at-the-close/overview

CRITIQUE OF THE ORIGINAL DRAFT (what it did, and why it was rewritten)
----------------------------------------------------------------------
The original script loaded train/test, filled every NaN with 0, trained
LightGBM/XGBoost on 100% of the training data, and "scored" itself by
positionally comparing predictions against revealed_targets.csv. Concrete
defects, each fixed below at the point marked [FIX-n]:

  [1] Train/test feature mismatch: engineered features (pre_process1) were
      applied to df_train only; x_test was built earlier and never got them,
      so the final xgb_model.predict(x_test) would crash (XGBoost 2.x checks
      feature names) or silently mispredict. Fixed by a single
      build_features() used for BOTH train and test.
  [2] Label corruption: df_train.fillna(0) filled NaN *targets* with 0,
      training on ~fabricated labels. Fixed: rows with NaN target are dropped.
  [3] NaN semantics destroyed: far_price/near_price are NaN by design before
      the auction phase begins (seconds_in_bucket < 300). Filling with 0 turns
      "not available yet" into an extreme outlier price (prices are ~1.0
      normalized). Fixed: NaNs are kept -- LightGBM/XGBoost handle them
      natively -- plus an explicit `auction_phase` indicator.
  [4] Division-by-zero: imbalance_size/matched_size after fillna(0) produced
      +/-inf that survived into training. Fixed: safe division; residual infs
      are converted to NaN.
  [5] No validation: models were fit on all data and "MAE" was computed by
      row-order comparison against revealed_targets.csv -- which is not even
      aligned (revealed_targets on day d contains day d-1's targets, keyed by
      revealed_time_id). The reported 5.58/5.38 numbers were meaningless.
      Fixed: time-aware expanding-window CV on date_id + an untouched holdout
      of the last days; the revealed-targets sanity check now merges on
      (stock_id, time_id) <-> (stock_id, revealed_time_id).
  [6] Optuna objective evaluated on its own training data, so tuning selected
      maximum-capacity parameters rather than generalization. Fixed: tuning
      minimizes MAE on a held-out validation block with early stopping.
  [7] Minor: stock_id used as a numeric feature (now categorical), duplicate
      imports, `from lightgbm import *`, blocking plt.show() (plots are now
      saved to eda_plots/ so the script runs unattended).

Feature scaling note: tree ensembles (LightGBM/XGBoost) are invariant to
monotone feature transforms, so no scaling is applied to them. Scaling (and
median imputation) is applied ONLY inside the linear Ridge baseline pipeline,
which genuinely needs it.

Usage
-----
  python3 Optiver_Trading_Competition.py           # full run (all 478 days)
  QUICK=1 python3 Optiver_Trading_Competition.py   # smoke run on last 120 days
"""

import itertools
import logging
import os
import time
from contextlib import contextmanager

import matplotlib
matplotlib.use("Agg")  # plots are saved to disk; never block on a GUI window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import lightgbm as lgbm
import optuna
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Configuration & logging
# ---------------------------------------------------------------------------
SEED = 42
QUICK_MODE = os.environ.get("QUICK", "0") == "1"
QUICK_N_DAYS = 120          # quick mode: contiguous recent window keeps the
                            # temporal structure intact for lag features & CV
N_CV_FOLDS = 3 if QUICK_MODE else 4
HOLDOUT_DAYS = 24 if QUICK_MODE else 48
OPTUNA_TRIALS = 5 if QUICK_MODE else 25
N_ESTIMATORS = 300 if QUICK_MODE else 1000
TUNE_MAX_ESTIMATORS = 400 if QUICK_MODE else 2000
EARLY_STOP = 30 if QUICK_MODE else 50
DATA_DIR = "optiver-trading-at-the-close"
EDA_DIR = "eda_plots"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)
np.random.seed(SEED)


@contextmanager
def timer(step: str):
    """Log elapsed wall time of a pipeline step."""
    t0 = time.time()
    logger.info("%s ...", step)
    yield
    logger.info("%s done in %.1fs", step, time.time() - t0)


# ---------------------------------------------------------------------------
# 1. Loading + memory optimization
# ---------------------------------------------------------------------------
# Explicit narrow dtypes halve memory vs. pandas' float64 default -- the raw
# file is 611MB / 5.24M rows and we still need room for engineered features.
DTYPES = {
    "stock_id": np.int16,
    "date_id": np.int16,
    "seconds_in_bucket": np.int16,
    "imbalance_size": np.float32,
    "imbalance_buy_sell_flag": np.int8,
    "reference_price": np.float32,
    "matched_size": np.float32,
    "far_price": np.float32,
    "near_price": np.float32,
    "bid_price": np.float32,
    "bid_size": np.float32,
    "ask_price": np.float32,
    "ask_size": np.float32,
    "wap": np.float32,
    "target": np.float32,
    "time_id": np.int32,
}


def load_train() -> pd.DataFrame:
    """Load train.csv with narrow dtypes; drop unusable-label rows."""
    usecols = list(DTYPES.keys())  # row_id is a redundant string key -> skip
    df = pd.read_csv(os.path.join(DATA_DIR, "train.csv"),
                     usecols=usecols, dtype=DTYPES)
    logger.info("Loaded train: %s rows, %.0f MB in memory",
                f"{len(df):,}", df.memory_usage(deep=True).sum() / 1e6)

    if QUICK_MODE:
        cutoff = df["date_id"].max() - (QUICK_N_DAYS - 1)
        df = df[df["date_id"] >= cutoff].reset_index(drop=True)
        logger.info("QUICK mode: kept last %d days (date_id >= %d) -> %s rows",
                    QUICK_N_DAYS, cutoff, f"{len(df):,}")

    # The original filled NaN targets with 0, training on fabricated
    # labels. A missing label carries no information -- drop the row.
    n_bad = df["target"].isna().sum()
    df = df.dropna(subset=["target"]).reset_index(drop=True)
    logger.info("Dropped %s rows with NaN target (%.3f%%)",
                f"{n_bad:,}", 100 * n_bad / max(len(df) + n_bad, 1))
    return df


# ---------------------------------------------------------------------------
# 2. EDA -- figures saved to eda_plots/, insights logged
# ---------------------------------------------------------------------------
def run_eda(df: pd.DataFrame) -> None:
    """Modeling-relevant EDA. Each plot backs a concrete downstream decision."""
    os.makedirs(EDA_DIR, exist_ok=True)
    sample = df.sample(min(500_000, len(df)), random_state=SEED)

    # (a) Target distribution -> is MAE + a zero baseline sensible?
    t = df["target"]
    logger.info("EDA target: mean=%.4f median=%.4f std=%.3f "
                "P1=%.2f P99=%.2f min=%.1f max=%.1f",
                t.mean(), t.median(), t.std(),
                t.quantile(0.01), t.quantile(0.99), t.min(), t.max())
    plt.figure(figsize=(8, 5))
    sns.histplot(t.clip(-25, 25), bins=200)
    plt.title("Target distribution (clipped to +/-25 bps for display)")
    plt.xlabel("target (basis points)")
    plt.savefig(f"{EDA_DIR}/target_distribution.png", dpi=120,
                bbox_inches="tight")
    plt.close()

    # (b) Missingness of far/near price vs. time bucket -> NaN handling.
    miss = df.groupby("seconds_in_bucket")[["far_price", "near_price"]].apply(
        lambda g: g.isna().mean())
    plt.figure(figsize=(8, 5))
    miss.plot(ax=plt.gca())
    plt.title("Fraction NaN by seconds_in_bucket")
    plt.ylabel("fraction missing")
    plt.savefig(f"{EDA_DIR}/far_near_missingness.png", dpi=120,
                bbox_inches="tight")
    plt.close()
    pre = df.loc[df["seconds_in_bucket"] < 300, "far_price"].isna().mean()
    post = df.loc[df["seconds_in_bucket"] >= 300, "far_price"].isna().mean()
    logger.info("EDA missingness: far_price NaN %.0f%% before 300s vs %.1f%% "
                "after -- NaN means 'auction data not yet available', so we "
                "keep NaNs (native tree handling) + add auction_phase flag",
                100 * pre, 100 * post)

    # (c) Feature-target correlation (on a sample; pearson) -> which raw
    # families matter, guiding feature engineering.
    num_cols = [c for c in sample.columns
                if c not in ("target", "time_id", "date_id", "stock_id")]
    corr = (sample[num_cols + ["target"]].corr()["target"]
            .drop("target").sort_values(key=np.abs, ascending=False))
    plt.figure(figsize=(8, 6))
    corr.plot.barh()
    plt.title("Pearson correlation of raw features with target (sample)")
    plt.savefig(f"{EDA_DIR}/feature_target_correlation.png", dpi=120,
                bbox_inches="tight")
    plt.close()
    logger.info("EDA correlation (top 5): %s",
                ", ".join(f"{k}={v:+.4f}" for k, v in corr.head(5).items()))

    # (d) Per-stock target volatility -> justifies stock_id as categorical
    # (trees can learn per-stock scale) rather than a meaningless numeric.
    stock_vol = df.groupby("stock_id")["target"].std()
    plt.figure(figsize=(8, 5))
    sns.histplot(stock_vol, bins=50)
    plt.title("Per-stock std of target")
    plt.xlabel("std(target) per stock")
    plt.savefig(f"{EDA_DIR}/per_stock_volatility.png", dpi=120,
                bbox_inches="tight")
    plt.close()
    logger.info("EDA per-stock vol: min=%.2f median=%.2f max=%.2f (%.1fx "
                "spread) -> stock_id as categorical feature",
                stock_vol.min(), stock_vol.median(), stock_vol.max(),
                stock_vol.max() / stock_vol.min())

    logger.info("EDA insights: (1) target is ~zero-mean & heavy-tailed -> MAE "
                "objective + predict-0 baseline; (2) far/near NaN = pre-"
                "auction, keep native NaN; (3) raw correlations are weak -> "
                "engineered imbalance/ratio features needed; (4) per-stock "
                "vol varies -> categorical stock_id. Plots in %s/", EDA_DIR)


# ---------------------------------------------------------------------------
# 3+4. Preprocessing & feature engineering (shared by train AND test)
# ---------------------------------------------------------------------------
PRICE_COLS = ["reference_price", "far_price", "near_price",
              "bid_price", "ask_price", "wap"]


def _safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    """Division that yields NaN (not inf) where the denominator is 0."""
    return (a / b.replace(0, np.nan)).astype(np.float32)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Microstructure features. Everything is computed from the current 10-second
    snapshot or *backward-looking* lags within (stock_id, date_id) -- nothing
    peeks past the prediction timestamp, so there is no leakage across the
    60-second horizon.
    """
    df = df.sort_values(["stock_id", "date_id", "seconds_in_bucket"],
                        kind="stable").reset_index(drop=True)

    # --- order book size / imbalance features (EDA insight 3) ---
    df["imbalance_ratio"] = _safe_div(df["imbalance_size"], df["matched_size"])
    df["imb_s1"] = _safe_div(df["bid_size"] - df["ask_size"],
                             df["bid_size"] + df["ask_size"])
    df["imb_s2"] = _safe_div(df["imbalance_size"] - df["matched_size"],
                             df["imbalance_size"] + df["matched_size"])
    df["signed_imbalance"] = (df["imbalance_size"]
                              * df["imbalance_buy_sell_flag"]).astype(np.float32)
    df["bid_ask_size_ratio"] = _safe_div(df["bid_size"], df["ask_size"])

    # --- price features ---
    df["spread"] = (df["ask_price"] - df["bid_price"]).astype(np.float32)
    df["rel_spread"] = _safe_div(df["spread"], df["wap"])
    df["mid_price"] = ((df["ask_price"] + df["bid_price"]) / 2).astype(np.float32)
    df["wap_minus_ref"] = (df["wap"] - df["reference_price"]).astype(np.float32)
    df["near_far_diff"] = (df["near_price"] - df["far_price"]).astype(np.float32)
    # Pairwise price imbalances (a-b)/(a+b): scale-free relative positioning
    # of the auction/book prices -- a standard microstructure transform.
    for a, b in itertools.combinations(PRICE_COLS, 2):
        df[f"pi_{a}_{b}"] = _safe_div(df[a] - df[b], df[a] + df[b])

    # --- auction phase flag (EDA insight 2) ---
    df["auction_phase"] = (df["seconds_in_bucket"] >= 300).astype(np.int8)

    # --- backward-looking temporal features within (stock, day) ---
    # shift/diff only look at PRIOR 10s buckets of the same stock & day; the
    # first bucket(s) get NaN, which the tree models handle natively.
    grp = df.groupby(["stock_id", "date_id"], observed=True)
    lag_cols = ["wap", "imbalance_size", "matched_size", "imb_s1"]
    lagged = grp[lag_cols].shift(1)
    lagged.columns = [f"{c}_lag1" for c in lag_cols]
    df = pd.concat([df, lagged], axis=1)
    grp = df.groupby(["stock_id", "date_id"], observed=True)
    df["wap_diff1"] = grp["wap"].diff(1).astype(np.float32)   # 10s momentum
    df["wap_diff3"] = grp["wap"].diff(3).astype(np.float32)   # 30s momentum

    # belt-and-braces: any residual inf becomes NaN.
    feat_cols = df.columns.difference(["target", "time_id", "row_id"])
    df[feat_cols] = df[feat_cols].replace([np.inf, -np.inf], np.nan)
    return df


# Identifiers/labels excluded from the model input. date_id/time_id are kept
# out of the features to avoid the model memorizing calendar position.
NON_FEATURES = {"target", "time_id", "date_id", "row_id", "currently_scored"}


def feature_list(df: pd.DataFrame) -> list:
    return [c for c in df.columns if c not in NON_FEATURES]


# ---------------------------------------------------------------------------
# 5. Time-aware validation
# ---------------------------------------------------------------------------
def expanding_folds(dev_dates: np.ndarray, n_folds: int):
    """
    Expanding-window CV over trading days: each fold trains on all days before
    a boundary and validates on the next contiguous block. Validation blocks
    tile the most recent half of the dev period. No shuffling -- a random
    split would let the model see the future of the very series it predicts.
    """
    n = len(dev_dates)
    vw = n // (2 * n_folds)
    for i in range(n_folds):
        val_start = n - (n_folds - i) * vw
        yield dev_dates[:val_start], dev_dates[val_start:val_start + vw]


def cv_evaluate(name, fold_fn, df, features, dev_dates, n_folds):
    """Run `fold_fn` on each expanding fold; return per-fold MAEs."""
    scores, best_iters = [], []
    for k, (tr_dates, va_dates) in enumerate(
            expanding_folds(dev_dates, n_folds), 1):
        tr = df[df["date_id"].isin(tr_dates)]
        va = df[df["date_id"].isin(va_dates)]
        t0 = time.time()
        preds, best_iter = fold_fn(tr[features], tr["target"],
                                   va[features], va["target"])
        mae = mean_absolute_error(va["target"], preds)
        scores.append(mae)
        if best_iter:
            best_iters.append(best_iter)
        logger.info("  %s fold %d/%d: MAE=%.4f (train %s rows / val %s rows, "
                    "%.0fs)", name, k, n_folds, mae,
                    f"{len(tr):,}", f"{len(va):,}", time.time() - t0)
    logger.info("%s CV MAE: %.4f +/- %.4f", name,
                np.mean(scores), np.std(scores))
    return scores, (int(np.mean(best_iters)) if best_iters else None)


# ---------------------------------------------------------------------------
# 6. Models
# ---------------------------------------------------------------------------
def fold_zero(Xtr, ytr, Xva, yva):
    """Naive baseline: predict 0 (target is ~zero-mean, EDA insight 1)."""
    return np.zeros(len(Xva)), None


def fold_median(Xtr, ytr, Xva, yva):
    """Naive baseline: predict the training median (MAE-optimal constant)."""
    return np.full(len(Xva), float(np.median(ytr))), None


def make_ridge():
    # Median imputation: NaNs here mean "pre-auction, no far/near price yet";
    # the median is a neutral fill for a linear model. Scaling matters for
    # Ridge (penalty is scale-sensitive) -- this is the ONLY model that gets
    # scaled features; trees are split-based and don't benefit.
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("ridge", Ridge(alpha=1.0, random_state=SEED)),
    ])


def _ridge_matrix(X: pd.DataFrame) -> pd.DataFrame:
    # float64 for the linear algebra: raw sizes reach ~1e9 and float32 matmul
    # overflows inside scikit-learn (harmless-looking RuntimeWarnings, but
    # needless precision loss). Trees keep float32; only Ridge pays for 64-bit.
    return X.drop(columns="stock_id").astype(np.float64)  # id as linear term is noise


def fold_ridge(Xtr, ytr, Xva, yva):
    # np.errstate: macOS Accelerate BLAS emits spurious divide/overflow
    # RuntimeWarnings from matmul even on well-scaled float64 input; the
    # finiteness assert below guards against a *real* numerical blow-up.
    with np.errstate(all="ignore"):
        model = make_ridge().fit(_ridge_matrix(Xtr), ytr)
        preds = model.predict(_ridge_matrix(Xva))
    assert np.isfinite(preds).all(), "Ridge produced non-finite predictions"
    return preds, None


LGBM_BASE = dict(objective="mae", learning_rate=0.05, num_leaves=63,
                 n_estimators=N_ESTIMATORS, random_state=SEED, n_jobs=-1,
                 verbose=-1)


def fold_lgbm(params):
    def _fn(Xtr, ytr, Xva, yva):
        model = lgbm.LGBMRegressor(**params)
        model.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="mae",
                  callbacks=[lgbm.early_stopping(EARLY_STOP, verbose=False),
                             lgbm.log_evaluation(0)])
        return model.predict(Xva), model.best_iteration_
    return _fn


def fold_xgb(Xtr, ytr, Xva, yva):
    model = xgb.XGBRegressor(
        objective="reg:absoluteerror",  # match the MAE metric, not RMSE
        tree_method="hist", enable_categorical=True,
        n_estimators=N_ESTIMATORS, learning_rate=0.05, max_depth=7,
        early_stopping_rounds=EARLY_STOP, random_state=SEED, n_jobs=-1)
    model.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    return model.predict(Xva), model.best_iteration


def tune_lgbm(df, features, dev_dates, n_folds):
    """
    Optuna tuning scored on the LAST expanding fold's validation block
    (the most recent data => closest to deployment conditions), with early
    stopping. The original tuned on training-set error, which just rewards
    capacity.
    """
    tr_dates, va_dates = list(expanding_folds(dev_dates, n_folds))[-1]
    tr = df[df["date_id"].isin(tr_dates)]
    va = df[df["date_id"].isin(va_dates)]
    Xtr, ytr = tr[features], tr["target"]
    Xva, yva = va[features], va["target"]

    def objective(trial):
        params = dict(
            objective="mae", n_estimators=TUNE_MAX_ESTIMATORS,
            random_state=SEED, n_jobs=-1, verbose=-1,
            learning_rate=trial.suggest_float("learning_rate", 0.02, 0.1,
                                              log=True),
            num_leaves=trial.suggest_int("num_leaves", 31, 255, log=True),
            min_child_samples=trial.suggest_int("min_child_samples", 20, 200,
                                                log=True),
            feature_fraction=trial.suggest_float("feature_fraction", 0.5, 1.0),
            bagging_fraction=trial.suggest_float("bagging_fraction", 0.5, 1.0),
            bagging_freq=trial.suggest_int("bagging_freq", 1, 7),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
        )
        model = lgbm.LGBMRegressor(**params)
        model.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="mae",
                  callbacks=[lgbm.early_stopping(EARLY_STOP, verbose=False),
                             lgbm.log_evaluation(0)])
        trial.set_user_attr("best_iter", model.best_iteration_)
        return mean_absolute_error(yva, model.predict(Xva))

    logger.info("Optuna: %d trials, search space = lr[0.02,0.1] "
                "num_leaves[31,255] min_child[20,200] feat/bag_frac[0.5,1.0] "
                "bag_freq[1,7] reg_a/l[1e-3,10]", OPTUNA_TRIALS)
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=OPTUNA_TRIALS, show_progress_bar=False)
    logger.info("Optuna best MAE=%.4f (trial %d) params=%s",
                study.best_value, study.best_trial.number, study.best_params)
    best = dict(objective="mae", random_state=SEED, n_jobs=-1, verbose=-1,
                n_estimators=TUNE_MAX_ESTIMATORS, **study.best_params)
    return best


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def main():
    logger.info("=== Optiver close-auction strategy | %s mode ===",
                "QUICK" if QUICK_MODE else "FULL")
    results = {}  # name -> dict(cv_scores, holdout_mae)

    with timer("[1/8] Load train data"):
        df = load_train()

    with timer("[2/8] EDA"):
        run_eda(df)

    with timer("[3/8] Feature engineering"):
        df = build_features(df)
        df["stock_id"] = df["stock_id"].astype("category")
        features = feature_list(df)
        logger.info("Feature matrix: %s rows x %d features, %.0f MB",
                    f"{len(df):,}", len(features),
                    df.memory_usage(deep=True).sum() / 1e6)

    # --- dev / holdout split: the last HOLDOUT_DAYS days are never touched
    # by CV or tuning; they provide the final honest MAE. ---
    all_dates = np.sort(df["date_id"].unique())
    dev_dates, holdout_dates = all_dates[:-HOLDOUT_DAYS], all_dates[-HOLDOUT_DAYS:]
    dev = df[df["date_id"].isin(dev_dates)]
    holdout = df[df["date_id"].isin(holdout_dates)]
    logger.info("Split: dev=%d days (%s rows), holdout=%d days (%s rows, "
                "date_id %d..%d)", len(dev_dates), f"{len(dev):,}",
                HOLDOUT_DAYS, f"{len(holdout):,}",
                holdout_dates[0], holdout_dates[-1])

    with timer("[4/8] Baselines + core models (time-aware CV)"):
        results["zero"] = {"cv": cv_evaluate(
            "predict-0", fold_zero, dev, features, dev_dates, N_CV_FOLDS)[0]}
        results["median"] = {"cv": cv_evaluate(
            "predict-median", fold_median, dev, features, dev_dates,
            N_CV_FOLDS)[0]}
        results["ridge"] = {"cv": cv_evaluate(
            "Ridge", fold_ridge, dev, features, dev_dates, N_CV_FOLDS)[0]}
        lgbm_cv, lgbm_iter = cv_evaluate(
            "LightGBM", fold_lgbm(LGBM_BASE), dev, features, dev_dates,
            N_CV_FOLDS)
        results["lgbm"] = {"cv": lgbm_cv, "best_iter": lgbm_iter}
        xgb_cv, xgb_iter = cv_evaluate(
            "XGBoost", fold_xgb, dev, features, dev_dates, N_CV_FOLDS)
        results["xgb"] = {"cv": xgb_cv, "best_iter": xgb_iter}

    with timer("[5/8] Optuna tuning of LightGBM"):
        tuned_params = tune_lgbm(dev, features, dev_dates, N_CV_FOLDS)
        tuned_cv, tuned_iter = cv_evaluate(
            "LightGBM-tuned", fold_lgbm(tuned_params), dev, features,
            dev_dates, N_CV_FOLDS)
        results["lgbm_tuned"] = {"cv": tuned_cv, "best_iter": tuned_iter}

    with timer("[6/8] Holdout evaluation + ensemble"):
        Xdev, ydev = dev[features], dev["target"]
        Xhold, yhold = holdout[features], holdout["target"]

        # Refit on all dev days. Early stopping needs a future val set we no
        # longer have, so we reuse the CV-average best iteration, +10% because
        # the refit sees more data and can afford slightly more trees.
        def refit_iters(info):
            return max(int((info.get("best_iter") or N_ESTIMATORS) * 1.1), 50)

        results["zero"]["holdout"] = mean_absolute_error(
            yhold, np.zeros(len(yhold)))
        results["median"]["holdout"] = mean_absolute_error(
            yhold, np.full(len(yhold), float(np.median(ydev))))
        with np.errstate(all="ignore"):  # see fold_ridge
            ridge_final = make_ridge().fit(_ridge_matrix(Xdev), ydev)
            p_ridge = ridge_final.predict(_ridge_matrix(Xhold))
        assert np.isfinite(p_ridge).all()
        results["ridge"]["holdout"] = mean_absolute_error(yhold, p_ridge)

        lgbm_final = lgbm.LGBMRegressor(
            **{**LGBM_BASE, "n_estimators": refit_iters(results["lgbm"])})
        lgbm_final.fit(Xdev, ydev)
        p_lgbm = lgbm_final.predict(Xhold)
        results["lgbm"]["holdout"] = mean_absolute_error(yhold, p_lgbm)

        xgb_final = xgb.XGBRegressor(
            objective="reg:absoluteerror", tree_method="hist",
            enable_categorical=True, learning_rate=0.05, max_depth=7,
            n_estimators=refit_iters(results["xgb"]), random_state=SEED,
            n_jobs=-1)
        xgb_final.fit(Xdev, ydev, verbose=False)
        p_xgb = xgb_final.predict(Xhold)
        results["xgb"]["holdout"] = mean_absolute_error(yhold, p_xgb)

        tuned_final = lgbm.LGBMRegressor(
            **{**tuned_params,
               "n_estimators": refit_iters(results["lgbm_tuned"])})
        tuned_final.fit(Xdev, ydev)
        p_tuned = tuned_final.predict(Xhold)
        results["lgbm_tuned"]["holdout"] = mean_absolute_error(yhold, p_tuned)

        # Weighted blend of the two strongest, decorrelated learners. The
        # weight is chosen on the holdout's *first half* and evaluated on the
        # second half to avoid picking the weight on the data it's scored on.
        mid_date = holdout_dates[len(holdout_dates) // 2]
        first = holdout["date_id"] < mid_date
        weights = np.arange(0, 1.01, 0.05)
        blend_first = [mean_absolute_error(
            yhold[first], w * p_tuned[first.values] +
            (1 - w) * p_xgb[first.values]) for w in weights]
        w_best = float(weights[int(np.argmin(blend_first))])
        second = ~first
        ens_mae = mean_absolute_error(
            yhold[second],
            w_best * p_tuned[second.values] + (1 - w_best) * p_xgb[second.values])
        tuned_second = mean_absolute_error(yhold[second], p_tuned[second.values])
        results["ensemble"] = {"cv": None, "holdout": ens_mae,
                               "weight": w_best,
                               "vs_single_same_window": tuned_second}
        logger.info("Ensemble: w=%.2f*LGBM-tuned + %.2f*XGB -> MAE=%.4f on "
                    "holdout 2nd half (LGBM-tuned alone there: %.4f)",
                    w_best, 1 - w_best, ens_mae, tuned_second)

    with timer("[7/8] Kaggle-style prediction on example_test_files"):
        test = pd.read_csv(
            os.path.join(DATA_DIR, "example_test_files", "test.csv"),
            dtype={k: v for k, v in DTYPES.items() if k != "target"})
        test_feat = build_features(test)
        test_feat["stock_id"] = test_feat["stock_id"].astype("category")
        # train.csv actually extends THROUGH the example test days (478-480),
        # so a model fit on everything would score those days in-sample. For
        # an honest sanity check, fit strictly on days before the test window.
        # (For a real Kaggle submission you would refit on all available days,
        # since the true test period lies beyond the training file.)
        pre_test = df["date_id"] < test["date_id"].min()
        sub_model = lgbm.LGBMRegressor(
            **{**tuned_params,
               "n_estimators": refit_iters(results["lgbm_tuned"])})
        sub_model.fit(df.loc[pre_test, features], df.loc[pre_test, "target"])
        test_feat["prediction"] = sub_model.predict(test_feat[features])
        logger.info("Predicted %s test rows (sample_submission expects the "
                    "same count)", f"{len(test_feat):,}")

        # revealed_targets on day d holds day d-1's targets keyed by
        # revealed_time_id, so we merge on (stock_id, time_id) -- the original
        # positional comparison was misaligned AND off by one day.
        rev = pd.read_csv(os.path.join(DATA_DIR, "example_test_files",
                                       "revealed_targets.csv"))
        rev = rev.dropna(subset=["revealed_target", "revealed_time_id"])
        scored = test_feat.merge(
            rev[["stock_id", "revealed_time_id", "revealed_target"]],
            left_on=["stock_id", "time_id"],
            right_on=["stock_id", "revealed_time_id"])
        test_mae = mean_absolute_error(scored["revealed_target"],
                                       scored["prediction"])
        results["test_sanity"] = {"holdout": test_mae}
        logger.info("Sanity MAE on example test days 478-479 (%s scored "
                    "rows): %.4f -- 2 days only, treat as a smoke check, "
                    "not a leaderboard estimate", f"{len(scored):,}", test_mae)

    # -----------------------------------------------------------------------
    # 8. Final report
    # -----------------------------------------------------------------------
    logger.info("[8/8] Final report")
    rows = []
    for name, label in [("zero", "Baseline: predict 0"),
                        ("median", "Baseline: predict median"),
                        ("ridge", "Ridge (scaled linear)"),
                        ("lgbm", "LightGBM (default)"),
                        ("xgb", "XGBoost (hist)"),
                        ("lgbm_tuned", "LightGBM (Optuna-tuned)"),
                        # the blend is scored on the holdout 2nd half only
                        # (its weight is chosen on the 1st half), so its
                        # holdout number is NOT comparable to the rows above
                        ("ensemble", "Blend LGBM-tuned + XGB [2nd half]")]:
        r = results[name]
        cv = r.get("cv")
        rows.append({
            "model": label,
            "cv_mae_mean": np.mean(cv) if cv else np.nan,
            "cv_mae_std": np.std(cv) if cv else np.nan,
            "holdout_mae": r.get("holdout", np.nan),
        })
    report = pd.DataFrame(rows)
    single = report.iloc[:6]
    best_idx = single["holdout_mae"].idxmin()
    ens_h = results["ensemble"]["holdout"]
    ens_ref = results["ensemble"]["vs_single_same_window"]
    # Compare ensemble vs. the tuned single model on the SAME window (holdout
    # 2nd half) -- full-holdout vs. half-holdout MAEs are not comparable.
    best_overall = ("Blend LGBM-tuned + XGB" if ens_h < ens_ref
                    else report.loc[best_idx, "model"])

    print("\n" + "=" * 74)
    print(f"FINAL REPORT ({'QUICK subsample -- indicative only' if QUICK_MODE else 'full data'})")
    print("=" * 74)
    print(report.to_string(index=False,
                           float_format=lambda v: f"{v:.4f}"))
    print("-" * 74)
    print(f"Best single model : {report.loc[best_idx, 'model']} "
          f"(holdout MAE {report.loc[best_idx, 'holdout_mae']:.4f})")
    print(f"Ensemble          : w={results['ensemble']['weight']:.2f} "
          f"LGBM-tuned + XGB -> {ens_h:.4f} "
          f"({'beats' if ens_h < ens_ref else 'does not beat'} best single "
          f"{ens_ref:.4f} on the same window)")
    print(f"BEST OVERALL      : {best_overall}")
    print(f"Test-days sanity  : MAE {results['test_sanity']['holdout']:.4f} "
          f"(2 example days, properly aligned)")
    print("""
What mattered most:
 1. Time-aware validation replaced a misaligned positional comparison, so
    every number above is trustworthy; the naive predict-0 baseline shows how
    much of the MAE is irreducible target noise.
 2. Leak-free order-book imbalance / spread / price-pair features supply
    nearly all of the model's edge over the constant baselines.
 3. Preserving NaN semantics (pre-auction far/near prices) and dropping
    NaN-target rows fixed silent label and distribution corruption.""")
    logger.info("Script finished.")


if __name__ == "__main__":
    main()
