"""
Optiver "Trading at the Close" -- CatBoost + GRU + Temporal Transformer ensemble
================================================================================
Explores whether adding a CatBoost model and two sequence models (GRU,
encoder-only Transformer) in a blended ensemble beats the tuned-LightGBM
baseline (full-data holdout MAE 5.8537 vs naive 5.9623; quick-mode window:
5.8837 vs 5.9786).

HONEST ASSESSMENT BEFORE BUILDING (Step-1 verdict)
--------------------------------------------------
* GRU -- conditionally justified. Each (stock_id, date_id) is an ordered
  series of 55 ten-second auction snapshots. The "sequence" fed to the GRU is
  the causal window of the last L=12 buckets (~120s) of scaled features for
  one stock on one day, left-padded at the start of the day. That differs
  from CatBoost's view, which sees one flat row per timestamp (current
  snapshot + hand-made lag columns). A GRU can learn trajectory shapes the
  hand-made lags only approximate. BUT: on tabular-ish data like this,
  well-tuned gradient boosting usually wins standalone; competition history
  says sequence models pay their way only as *diversity in a blend*
  (~0.005-0.02 MAE). Every model here must earn its blend weight from
  out-of-fold predictions or be reported as not worth it.
* Transformer -- weakest link, included with eyes open. A causal encoder-only
  Transformer over the SAME per-stock windows is partly redundant with the
  GRU (same information, different inductive bias). We build it anyway
  because it is the cheapest correct way to learn the architecture; if its
  blend weight lands at ~0 the final report says so. The more complementary
  variant (cross-sectional attention across the ~200 stocks at one timestamp,
  modeling the "vs synthetic index" structure) is a stretch goal, not built.
* CatBoost -- reasonable tabular anchor: reuses the baseline's 45 engineered
  features; ordered boosting + native categorical handling give mild
  diversity vs LightGBM.
* Leakage guards: sequence windows never cross the prediction point or a
  date boundary (left-pad + mask); scalers fit on the training fold only;
  blend weights chosen on out-of-fold predictions only; NN early stopping
  monitors the fold's validation block.
* Cost: full-data NN training is hours on a Mac (torch on Apple MPS).
  Develop with QUICK=1 (last 120 days); the same file scales to a full run.

COLLABORATION NOTE
------------------
The infrastructure (data, sequences, CV, blending, tuning harnesses, report)
is complete. The three model sections marked  >>> TODO(you) <<<  are yours to
implement; each has a concept explainer and an exact spec. The script runs at
every stage: unimplemented models are skipped with a log line, so you can
build CatBoost -> GRU -> Transformer incrementally and validate each with a
QUICK run before moving on.

Usage
-----
  QUICK=1 python3 Code/Optiver_DL_Ensemble.py   # development run (last 120 days)
  python3 Code/Optiver_DL_Ensemble.py           # full run (overnight-scale for NNs)
"""

import itertools
import logging
import os
import time
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

import lightgbm as lgbm
import optuna
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import RobustScaler

# Reuse the audited baseline pipeline -- same loading, features, fold logic
# and QUICK/holdout conventions, so every number here is comparable.
from Optiver_Trading_Competition import (
    LGBM_BASE, QUICK_MODE, SEED, build_features, expanding_folds,
    feature_list, load_train, timer,
)

try:
    from catboost import CatBoostRegressor
except ImportError:  # scaffold still runs before deps are installed
    CatBoostRegressor = None

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
LOOKBACK = 12                      # sequence length L: 12 buckets = 120s
HOLDOUT_DAYS = 24 if QUICK_MODE else 48   # matches the baseline exactly
N_CV_FOLDS = 3 if QUICK_MODE else 4
CATBOOST_TRIALS = 5 if QUICK_MODE else 15
NN_MAX_EPOCHS = 10 if QUICK_MODE else 15
NN_PATIENCE = 3
NN_BATCH = 4096
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
# Which base models to train (lgbm_ref always runs as the reference anchor).
# e.g. MODELS=catboost -> CatBoost + LightGBM two-GBDT blend, NNs skipped.
RUN_MODELS = set(os.environ.get("MODELS", "catboost,gru,transformer")
                 .split(","))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)
np.random.seed(SEED)
torch.manual_seed(SEED)

# Compact feature set for the NNs. Sequence models see L timesteps of each
# feature, so we keep the per-step vector small (cost) and scale-friendly
# (already ratio-like/bounded); big raw sizes go in as ratios instead.
NN_FEATURES = [
    "wap", "imb_s1", "imb_s2", "imbalance_ratio", "bid_ask_size_ratio",
    "rel_spread", "wap_minus_ref", "wap_diff1", "wap_diff3",
    "imbalance_buy_sell_flag", "auction_phase",
    "pi_reference_price_wap", "pi_bid_price_ask_price",
    "pi_far_price_near_price", "seconds_norm",
]


# ---------------------------------------------------------------------------
# Sequence machinery (infrastructure -- nothing to implement here)
# ---------------------------------------------------------------------------
class SeqDataset(Dataset):
    """
    Serves one training example per (stock, day, bucket t):
      x    : (L, F) float32 -- buckets [t-L+1 .. t], left-padded with zeros
      mask : (L,)  bool     -- True where the position is padding
      y    : ()    float32  -- target at bucket t
    Windows are sliced from per-(stock, day) arrays that were pre-padded with
    L-1 zero rows at the front, so no window can cross a date boundary or
    peek past bucket t. Memory stays O(rows) instead of O(rows * L).
    """

    def __init__(self, day_arr, group_of_row, pos_of_row, y):
        self.day_arr = day_arr            # (G, L-1+55, F)
        self.group_of_row = group_of_row  # (N,)
        self.pos_of_row = pos_of_row      # (N,) bucket index 0..54
        self.y = y                        # (N,)
        # mask templates: n leading pads -> first n positions masked
        self.masks = np.zeros((LOOKBACK, LOOKBACK), dtype=bool)
        for n in range(LOOKBACK):
            self.masks[n, :n] = True

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        g, p = self.group_of_row[i], self.pos_of_row[i]
        x = self.day_arr[g, p:p + LOOKBACK]          # ends at bucket p
        n_pad = max(0, LOOKBACK - 1 - p)
        return x, self.masks[n_pad], self.y[i]


def build_seq_dataset(df_sub: pd.DataFrame, scaler: RobustScaler) -> SeqDataset:
    """Scale NN features with a *fold-specific* scaler and pack per-day arrays."""
    feats = scaler.transform(df_sub[NN_FEATURES].to_numpy(dtype=np.float32))
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    # NaN->0 AFTER robust scaling: 0 is the scaled median, a neutral fill for
    # "auction data not yet available" -- unlike the raw-0 bug in the old code.

    groups = (df_sub.groupby(["stock_id", "date_id"], observed=True)
              .ngroup().to_numpy())
    pos = (df_sub["seconds_in_bucket"].to_numpy() // 10).astype(np.int32)
    day_arr = np.zeros((groups.max() + 1, LOOKBACK - 1 + 55, len(NN_FEATURES)),
                       dtype=np.float32)
    day_arr[groups, pos + LOOKBACK - 1] = feats   # front L-1 rows stay zero pad
    y = df_sub["target"].to_numpy(dtype=np.float32)
    return SeqDataset(day_arr, groups, pos, y)


def seq_loaders_for_fold(dev, tr_dates, va_dates):
    """Fold-safe loaders: scaler is fit ONLY on the training-days' rows."""
    tr = dev[dev["date_id"].isin(tr_dates)]
    va = dev[dev["date_id"].isin(va_dates)]
    scaler = RobustScaler().fit(tr[NN_FEATURES].to_numpy(dtype=np.float32))
    tr_ds, va_ds = build_seq_dataset(tr, scaler), build_seq_dataset(va, scaler)
    return (DataLoader(tr_ds, batch_size=NN_BATCH, shuffle=True),
            DataLoader(va_ds, batch_size=NN_BATCH * 4, shuffle=False),
            scaler)


# ---------------------------------------------------------------------------
# NN training harness (infrastructure)
# ---------------------------------------------------------------------------
def _predict_nn(model, loader):
    model.eval()
    preds = []
    with torch.no_grad():
        for x, mask, _ in loader:
            out = model(x.to(DEVICE), mask.to(DEVICE))
            preds.append(out.float().cpu().numpy())
    return np.concatenate(preds)


def train_nn(model: nn.Module, tr_loader, va_loader, ya, lr, name):
    """
    Generic loop: L1Loss (= the competition MAE), AdamW, early stopping on the
    fold's validation MAE. Returns (best model, its val predictions).
    """
    model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.L1Loss()
    best_mae, best_state, bad = np.inf, None, 0
    for epoch in range(1, NN_MAX_EPOCHS + 1):
        model.train()
        t0, running, nb = time.time(), 0.0, 0
        for x, mask, y in tr_loader:
            opt.zero_grad()
            loss = loss_fn(model(x.to(DEVICE), mask.to(DEVICE)),
                           y.to(DEVICE))
            loss.backward()
            opt.step()
            running += loss.item()
            nb += 1
        val_mae = mean_absolute_error(ya, _predict_nn(model, va_loader))
        logger.info("    %s epoch %d: train L1=%.4f val MAE=%.4f (%.0fs)",
                    name, epoch, running / max(nb, 1), val_mae,
                    time.time() - t0)
        if val_mae < best_mae - 1e-4:
            best_mae, bad = val_mae, 0
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= NN_PATIENCE:
                logger.info("    %s early stop at epoch %d (best %.4f)",
                            name, epoch, best_mae)
                break
    if best_state is None:
        raise RuntimeError(f"{name} training completed without a valid checkpoint")
    model.load_state_dict(best_state)
    return model, _predict_nn(model, va_loader)


# ===========================================================================
# >>> TODO(you) SECTION 1: CatBoost <<<
# ===========================================================================
# CONCEPT -- CatBoost in 60 seconds:
#   CatBoost is gradient boosting like LightGBM/XGBoost, with two twists:
#   (1) "ordered boosting", a permutation scheme that reduces the small
#       target-leakage inherent in standard boosting -- a source of diversity
#       vs LightGBM even on identical features; and
#   (2) native categorical features: pass cat_features=["stock_id"] and it
#       builds ordered target statistics for each stock internally -- no
#       one-hot/label encoding, and (like LGBM) NO feature scaling is needed
#       because tree splits are order-based, not distance-based.
#   NaNs in numeric features are handled natively (nan_mode="Min").
#
# YOUR TASK -- implement the two functions below.
#
# make_catboost(params) spec:
#   Return a CatBoostRegressor. Required settings:
#     loss_function="MAE"      <- match the competition metric
#     random_seed=SEED, verbose=0
#     cat_features=["stock_id"]
#     early_stopping_rounds=50
#     iterations=..., learning_rate=..., depth=..., l2_leaf_reg=...
#       -> take these from the `params` dict so the Optuna tuner
#          (tune_catboost below) can search them.
#
# fold_catboost(Xtr, ytr, Xva, yva, params) spec:
#   1) model = make_catboost(params)
#   2) model.fit(Xtr, ytr, eval_set=(Xva, yva))   # early stopping needs eval_set
#   3) return model.predict(Xva), model            # (val predictions, fitted model)
#   Note: Xtr/Xva arrive with stock_id as a plain int column (CatBoost wants
#   int/str categorical, not pandas category dtype -- the harness handles that).

CATBOOST_DEFAULTS = dict(iterations=300 if QUICK_MODE else 1000,
                         learning_rate=0.08, depth=8, l2_leaf_reg=3.0)


def make_catboost(params: Mapping[str, Any]):
    if CatBoostRegressor is None:
        raise RuntimeError(
            "CatBoost is unavailable; install the dependencies in requirements.txt"
        )
    return CatBoostRegressor(
        loss_function="MAE",
        random_seed=SEED,
        verbose=0,
        cat_features=["stock_id"],
        early_stopping_rounds=50,
        **params
    )


def fold_catboost(Xtr, ytr, Xva, yva,
                  params: Optional[Mapping[str, Any]] = None):
    if params is None:
        params = CATBOOST_DEFAULTS
    model = make_catboost(params)
    model.fit(Xtr, ytr, eval_set=(Xva, yva))
    return model.predict(Xva), model


# ===========================================================================
# >>> TODO(you) SECTION 2: GRU <<<
# ===========================================================================
# CONCEPT -- GRU in 60 seconds:
#   A GRU (Gated Recurrent Unit) reads a sequence step by step, carrying a
#   hidden state vector that it updates with learned "update" and "reset"
#   gates -- a cheaper cousin of the LSTM. Feeding it our (L=12, F=15) window
#   lets it summarize HOW the order book evolved over the last 120s into one
#   vector, from which a small MLP head predicts the 60s-ahead move.
#
# YOUR TASK -- implement GRURegressor(nn.Module).
#
# __init__(self, n_features, hidden, layers, dropout) spec:
#   self.gru  = nn.GRU(input_size=n_features, hidden_size=hidden,
#                      num_layers=layers, batch_first=True,
#                      dropout=dropout if layers > 1 else 0.0)
#   self.head = a small MLP: Linear(hidden -> hidden//2), ReLU,
#               Dropout(dropout), Linear(hidden//2 -> 1)
#
# forward(self, x, mask) spec:
#   x: (B, L, F) float32, mask: (B, L) bool (True = padding).
#   1) out, h = self.gru(x)     # h: (layers, B, hidden)
#   2) take the last layer's final hidden state: h[-1]  -> (B, hidden)
#   3) return self.head(h[-1]).squeeze(-1)              -> (B,)
#   You may IGNORE `mask` here: padding is all-zeros at the LEFT of the
#   window, so the GRU just warms up from zeros before real data arrives.
#   (The "proper" alternative, pack_padded_sequence, is not worth the
#   complexity at L=12.) The Transformer section does use the mask.

class GRURegressor(nn.Module):
    def __init__(self, n_features: int, hidden: int = 64, layers: int = 1,
                 dropout: float = 0.1):
        super().__init__()
        # TODO(you): define self.gru and self.head per the spec.
        self.gru = nn.GRU(input_size=n_features, hidden_size=hidden, num_layers=layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1)
        )

    def forward(self, x, mask):
        _, h = self.gru(x)
        return self.head(h[-1]).squeeze(-1)


# Small explicit grid instead of Optuna: each NN config costs minutes, so a
# Bayesian search is unaffordable; we log the space and pick by fold-val MAE.
GRU_CONFIGS = [
    dict(hidden=32, layers=1, dropout=0.1, lr=1e-3),
    dict(hidden=64, layers=1, dropout=0.1, lr=1e-3),
    dict(hidden=64, layers=2, dropout=0.2, lr=5e-4),
]


# ===========================================================================
# >>> TODO(you) SECTION 3: Temporal Transformer <<<
# ===========================================================================
# CONCEPT -- encoder-only Transformer in 90 seconds:
#   Instead of reading the window step by step like the GRU, self-attention
#   lets every timestep look at every (allowed) other timestep at once and
#   decide what matters. Three pieces you need:
#   (1) input projection: our F=15 features -> d_model dims (nn.Linear);
#   (2) positional embedding: attention is order-blind, so we ADD a learned
#       vector per position (nn.Embedding(L, d_model)) so the model knows
#       "10s ago" from "120s ago";
#   (3) masks: a CAUSAL mask (upper-triangular) forbids attending to future
#       positions, and the PADDING mask (given to you) hides left-pad slots.
#   Prediction: take the representation at the LAST position (the current
#   bucket -- with the causal mask it has seen the whole past) -> MLP head.
#
# YOUR TASK -- implement TemporalTransformer(nn.Module).
#
# __init__(self, n_features, d_model, heads, layers, dropout) spec:
#   self.proj    = nn.Linear(n_features, d_model)
#   self.pos_emb = nn.Embedding(LOOKBACK, d_model)
#   enc_layer    = nn.TransformerEncoderLayer(d_model=d_model, nhead=heads,
#                     dim_feedforward=2*d_model, dropout=dropout,
#                     batch_first=True, norm_first=True)
#   self.encoder = nn.TransformerEncoder(enc_layer, num_layers=layers)
#   self.head    = Linear(d_model -> d_model//2), ReLU, Dropout(dropout),
#                  Linear(d_model//2 -> 1)
#   causal mask (precompute once):
#     self.register_buffer("causal",
#         torch.triu(torch.ones(LOOKBACK, LOOKBACK, dtype=torch.bool), 1))
#
# forward(self, x, mask) spec:
#   x: (B, L, F), mask: (B, L) bool (True = padding).
#   1) h = self.proj(x) + self.pos_emb(torch.arange(L, device=x.device))
#   2) h = self.encoder(h, mask=self.causal, src_key_padding_mask=mask)
#   3) return self.head(h[:, -1]).squeeze(-1)   # last position = current bucket
#      (the last position is NEVER padding -- windows always end at a real row)

class TemporalTransformer(nn.Module):
    def __init__(self, n_features: int, d_model: int = 32, heads: int = 2,
                 layers: int = 1, dropout: float = 0.1):
        super().__init__()
        self.proj = nn.Linear(n_features, d_model)
        self.pos_emb = nn.Embedding(LOOKBACK, d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=heads,
                                               dim_feedforward=2*d_model, dropout=dropout,
                                               batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model//2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model//2, 1)
        )
        self.register_buffer("causal",
            torch.triu(torch.ones(LOOKBACK, LOOKBACK, dtype=torch.bool), 1))

    def forward(self, x, mask):
        h = self.proj(x) + self.pos_emb(torch.arange(LOOKBACK, device=x.device))
        h = self.encoder(h, mask=self.causal, src_key_padding_mask=mask)
        return self.head(h[:, -1]).squeeze(-1)


TRANSFORMER_CONFIGS = [
    dict(d_model=32, heads=2, layers=1, dropout=0.1, lr=1e-3),
    dict(d_model=64, heads=4, layers=2, dropout=0.1, lr=5e-4),
]


# ---------------------------------------------------------------------------
# Reference models (infrastructure): naive zero + baseline-style LightGBM,
# trained on the same folds so all comparisons are same-window.
# ---------------------------------------------------------------------------
def fold_zero(Xtr, ytr, Xva, yva, params=None):
    return np.zeros(len(Xva)), None


def fold_lgbm_ref(Xtr, ytr, Xva, yva, params=None):
    Xtr = Xtr.copy(); Xva = Xva.copy()
    Xtr["stock_id"] = Xtr["stock_id"].astype("category")
    Xva["stock_id"] = Xva["stock_id"].astype("category")
    model = lgbm.LGBMRegressor(**LGBM_BASE)
    model.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="mae",
              callbacks=[lgbm.early_stopping(50, verbose=False),
                         lgbm.log_evaluation(0)])
    return model.predict(Xva), model


# ---------------------------------------------------------------------------
# CatBoost tuning harness (infrastructure -- consumes YOUR make_catboost)
# ---------------------------------------------------------------------------
def tune_catboost(dev, features, dev_dates):
    """Optuna on the last fold's validation block (never on training error)."""
    make_catboost(CATBOOST_DEFAULTS)  # probe: clean skip if not implemented
    tr_dates, va_dates = list(expanding_folds(dev_dates, N_CV_FOLDS))[-1]
    tr = dev[dev["date_id"].isin(tr_dates)]
    va = dev[dev["date_id"].isin(va_dates)]

    def objective(trial):
        params = dict(
            iterations=CATBOOST_DEFAULTS["iterations"],
            learning_rate=trial.suggest_float("learning_rate", 0.02, 0.15,
                                              log=True),
            depth=trial.suggest_int("depth", 5, 10),
            l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 0.5, 20, log=True),
        )
        preds, _ = fold_catboost(tr[features], tr["target"],
                                 va[features], va["target"], params)
        return mean_absolute_error(va["target"], preds)

    logger.info("CatBoost Optuna: %d trials, space = lr[0.02,0.15] "
                "depth[5,10] l2_leaf_reg[0.5,20]", CATBOOST_TRIALS)
    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=CATBOOST_TRIALS)
    logger.info("CatBoost best MAE=%.4f params=%s",
                study.best_value, study.best_params)
    return {**CATBOOST_DEFAULTS, **study.best_params}


# ---------------------------------------------------------------------------
# CV / out-of-fold harness + blending (infrastructure)
# ---------------------------------------------------------------------------
def run_tabular_cv(name, fold_fn, dev, features, dev_dates, params=None):
    """OOF predictions over the expanding folds; returns (oof_df, last_model)."""
    frames, scores, last_model = [], [], None
    for k, (tr_d, va_d) in enumerate(expanding_folds(dev_dates, N_CV_FOLDS), 1):
        tr = dev[dev["date_id"].isin(tr_d)]
        va = dev[dev["date_id"].isin(va_d)]
        t0 = time.time()
        preds, last_model = fold_fn(tr[features], tr["target"],
                                    va[features], va["target"], params)
        mae = mean_absolute_error(va["target"], preds)
        scores.append(mae)
        frames.append(pd.DataFrame({"row": va.index, name: preds}))
        logger.info("  %s fold %d/%d: MAE=%.4f (%.0fs)", name, k, N_CV_FOLDS,
                    mae, time.time() - t0)
    logger.info("%s CV MAE: %.4f +/- %.4f", name, np.mean(scores),
                np.std(scores))
    return pd.concat(frames).set_index("row"), scores, last_model


def run_sequence_cv(name, model_ctor, configs, dev, dev_dates):
    """
    Config selection on the LAST fold only (NN fits are expensive), then OOF
    predictions across all folds with the winning config. Returns the last
    fold's trained model for holdout prediction: it was trained on all dev
    days except the final validation block, our best available NN refit.
    """
    folds = list(expanding_folds(dev_dates, N_CV_FOLDS))
    tr_d, va_d = folds[-1]
    tr_loader, va_loader, _ = seq_loaders_for_fold(dev, tr_d, va_d)
    ya = dev[dev["date_id"].isin(va_d)]["target"].to_numpy()

    logger.info("%s config search on last fold; space=%s", name, configs)
    best_cfg, best_mae = None, np.inf
    for cfg in configs:
        lr = cfg["lr"]
        arch = {k: v for k, v in cfg.items() if k != "lr"}
        model = model_ctor(n_features=len(NN_FEATURES), **arch)
        _, preds = train_nn(model, tr_loader, va_loader, ya, lr,
                            f"{name}{arch}")
        mae = mean_absolute_error(ya, preds)
        if mae < best_mae:
            best_cfg, best_mae = cfg, mae
    logger.info("%s best config: %s (MAE %.4f)", name, best_cfg, best_mae)
    if best_cfg is None:
        raise ValueError(f"{name} requires at least one model configuration")

    frames, scores, last_model = [], [], None
    for k, (tr_d, va_d) in enumerate(folds, 1):
        tr_loader, va_loader, _ = seq_loaders_for_fold(dev, tr_d, va_d)
        va = dev[dev["date_id"].isin(va_d)]
        arch = {k2: v for k2, v in best_cfg.items() if k2 != "lr"}
        model = model_ctor(n_features=len(NN_FEATURES), **arch)
        model, preds = train_nn(model, tr_loader, va_loader,
                                va["target"].to_numpy(), best_cfg["lr"],
                                f"{name} fold{k}")
        mae = mean_absolute_error(va["target"], preds)
        scores.append(mae)
        frames.append(pd.DataFrame({"row": va.index, name: preds}))
        logger.info("  %s fold %d/%d: MAE=%.4f", name, k, N_CV_FOLDS, mae)
        last_model = model
    logger.info("%s CV MAE: %.4f +/- %.4f", name, np.mean(scores),
                np.std(scores))
    return pd.concat(frames).set_index("row"), scores, last_model, best_cfg


def blend_weights(oof: pd.DataFrame, y: pd.Series,
                  names: Sequence[str]):
    """
    Simplex grid search (step 0.05) minimizing MAE on out-of-fold
    predictions. Chosen over least-squares stacking because our metric is
    MAE, not MSE, and a coarse grid over <=4 models is cheap and readable.
    """
    steps = 20
    best_w, best_mae = None, np.inf
    P = oof[names].to_numpy()
    yv = y.loc[oof.index].to_numpy()
    for combo in itertools.product(range(steps + 1), repeat=len(names)):
        if sum(combo) != steps:
            continue
        w = np.array(combo) / steps
        mae = np.mean(np.abs(yv - P @ w))
        if mae < best_mae:
            best_w, best_mae = w, mae
    if best_w is None:
        raise ValueError("At least one model is required to compute blend weights")
    return dict(zip(names, best_w)), best_mae


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def main():
    logger.info("=== CatBoost + GRU + Transformer ensemble | %s mode | "
                "device=%s ===", "QUICK" if QUICK_MODE else "FULL", DEVICE)

    with timer("[1/6] Load + features (reused from baseline)"):
        df = build_features(load_train())
        df["seconds_norm"] = (df["seconds_in_bucket"] / 540).astype(np.float32)
        features = feature_list(df)
        features.remove("seconds_norm")  # NN-only helper, not for the trees

    all_dates = np.sort(df["date_id"].unique())
    dev_dates, hold_dates = all_dates[:-HOLDOUT_DAYS], all_dates[-HOLDOUT_DAYS:]
    dev = df[df["date_id"].isin(dev_dates)]
    holdout = df[df["date_id"].isin(hold_dates)]
    logger.info("Split: dev=%d days (%s rows) holdout=%d days (%s rows)",
                len(dev_dates), f"{len(dev):,}", HOLDOUT_DAYS,
                f"{len(holdout):,}")

    oof_frames = []
    cv_scores: Dict[str, Any] = {}
    fitted: Dict[str, Any] = {}
    nn_cfgs: Dict[str, Any] = {}
    cb_params: Optional[Mapping[str, Any]] = None

    with timer("[2/6] Reference models"):
        _, cv_scores["predict-0"], _ = run_tabular_cv(
            "predict-0", fold_zero, dev, features, dev_dates)
        oof, cv_scores["lgbm_ref"], fitted["lgbm_ref"] = run_tabular_cv(
            "lgbm_ref", fold_lgbm_ref, dev, features, dev_dates)
        oof_frames.append(oof)

    with timer("[3/6] CatBoost (tuned)"):
        if "catboost" not in RUN_MODELS:
            logger.info("CatBoost disabled via MODELS env var")
        else:
            try:
                cb_params = tune_catboost(dev, features, dev_dates)
                oof, cv_scores["catboost"], fitted["catboost"] = run_tabular_cv(
                    "catboost", fold_catboost, dev, features, dev_dates,
                    cb_params)
                oof_frames.append(oof)
            except NotImplementedError as e:
                logger.warning("SKIPPED CatBoost: %s", e)

    with timer("[4/6] GRU"):
        if "gru" not in RUN_MODELS:
            logger.info("GRU disabled via MODELS env var")
        else:
            try:
                oof, scores, model, cfg = run_sequence_cv(
                    "gru", GRURegressor, GRU_CONFIGS, dev, dev_dates)
                cv_scores["gru"], fitted["gru"], nn_cfgs["gru"] = (
                    scores, model, cfg)
                oof_frames.append(oof)
            except NotImplementedError as e:
                logger.warning("SKIPPED GRU: %s", e)

    with timer("[5/6] Transformer"):
        if "transformer" not in RUN_MODELS:
            logger.info("Transformer disabled via MODELS env var")
        else:
            try:
                oof, scores, model, cfg = run_sequence_cv(
                    "transformer", TemporalTransformer, TRANSFORMER_CONFIGS,
                    dev, dev_dates)
                cv_scores["transformer"] = scores
                fitted["transformer"], nn_cfgs["transformer"] = model, cfg
                oof_frames.append(oof)
            except NotImplementedError as e:
                logger.warning("SKIPPED Transformer: %s", e)

    with timer("[6/6] Blend + holdout evaluation"):
        oof_all = pd.concat(oof_frames, axis=1).dropna()
        blend_names = [n for n in ("lgbm_ref", "catboost", "gru", "transformer")
                       if n in oof_all.columns]
        weights, oof_blend_mae = blend_weights(oof_all, dev["target"],
                                               blend_names)
        logger.info("Blend weights (OOF MAE %.4f): %s", oof_blend_mae,
                    {k: round(v, 2) for k, v in weights.items()})

        # Holdout predictions. Tabular models refit on all dev; NN models
        # reuse the last-fold model (trained on all dev minus the final
        # validation block -- the honest option without a leaky refit).
        hold_preds = {}
        hold_preds["predict-0"] = np.zeros(len(holdout))
        Xdev, ydev = dev[features], dev["target"]
        Xh = holdout[features]
        m = lgbm.LGBMRegressor(**LGBM_BASE).fit(
            Xdev.assign(stock_id=Xdev["stock_id"].astype("category")), ydev)
        hold_preds["lgbm_ref"] = m.predict(
            Xh.assign(stock_id=Xh["stock_id"].astype("category")))
        if "catboost" in blend_names:
            if cb_params is None:
                raise RuntimeError("CatBoost parameters were not initialized")
            # Freeze the tree count on development data. Passing holdout labels
            # to fold_catboost here previously selected a checkpoint on the
            # supposed test set, making its reported MAE optimistic.
            final_cb_params = {**cb_params,
                               "iterations": fitted["catboost"].tree_count_}
            mcb = make_catboost(final_cb_params)
            mcb.fit(Xdev, ydev)
            hold_preds["catboost"] = mcb.predict(Xh)
        for nn_name in ("gru", "transformer"):
            if nn_name in blend_names:
                tr_d, va_d = list(expanding_folds(dev_dates, N_CV_FOLDS))[-1]
                _, _, scaler = seq_loaders_for_fold(dev, tr_d, va_d)
                h_loader = DataLoader(build_seq_dataset(holdout, scaler),
                                      batch_size=NN_BATCH * 4, shuffle=False)
                hold_preds[nn_name] = _predict_nn(fitted[nn_name], h_loader)

        yh = holdout["target"].to_numpy()
        hold_mae = {n: mean_absolute_error(yh, p)
                    for n, p in hold_preds.items()}
        blend_pred = sum(weights[n] * hold_preds[n] for n in blend_names)
        hold_mae["BLEND"] = mean_absolute_error(yh, blend_pred)

    # ---------------- final report ----------------
    print("\n" + "=" * 72)
    print(f"ENSEMBLE REPORT ({'QUICK subsample' if QUICK_MODE else 'full data'})"
          f" -- baseline reference: tuned LightGBM 5.8537 holdout (full data)")
    print("=" * 72)
    rows = []
    for name in ("predict-0", "lgbm_ref", "catboost", "gru", "transformer"):
        if name in cv_scores:
            rows.append({"model": name,
                         "cv_mae": np.mean(cv_scores[name]),
                         "cv_std": np.std(cv_scores[name]),
                         "holdout_mae": hold_mae.get(name, np.nan),
                         "blend_weight": weights.get(name, np.nan)})
    rows.append({"model": "BLEND", "cv_mae": oof_blend_mae, "cv_std": np.nan,
                 "holdout_mae": hold_mae["BLEND"], "blend_weight": 1.0})
    report = pd.DataFrame(rows)
    print(report.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    best = report.loc[report["holdout_mae"].idxmin()]
    print("-" * 72)
    print(f"BEST: {best['model']} (holdout MAE {best['holdout_mae']:.4f})")
    verdict = ("worth it" if hold_mae["BLEND"] < min(
        hold_mae.get("lgbm_ref", np.inf), hold_mae.get("catboost", np.inf))
        else "NOT worth the added complexity on this evidence")
    print(f"VERDICT: blend vs best single GBDT -> {verdict}")
    if nn_cfgs:
        print(f"NN configs chosen: {nn_cfgs}")
    logger.info("Script finished.")


if __name__ == "__main__":
    main()
