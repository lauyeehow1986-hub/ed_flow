"""
eval_nhamcs_waittime.py
-----------------------
Benchmark arrival-to-provider waiting time prediction (`waittime_true_min` > 60 min
and continuous MAE/RMSE) across cluster-disjoint CDC NHAMCS 2022 ED hospitals.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor, Pool
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    mean_absolute_error,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

_THIS_DIR = Path(__file__).resolve().parent
for _p in (_THIS_DIR,):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

if sys.platform == "win32":
    sys.modules.setdefault("cvxopt", None)  # type: ignore[assignment]

import statsmodels.api as sm  # noqa: E402

NUM_COLS = [
    "acuity", "temperature_f", "heartrate", "resprate", "o2sat", "sbp", "dbp",
    "pain_numeric", "arrival_hour", "arrival_dow", "arrival_month",
    "diurnal_volume", "diurnal_median_los", "has_missing_vitals",
]
CAT_COLS = ["gender", "arrival_transport"]
TEXT_COL = "chiefcomplaint"


def _compute_ece_15bin(y_true: np.ndarray, probs: np.ndarray) -> float:
    bins = np.linspace(0.0, 1.0, 16)
    ece = 0.0
    n = len(y_true)
    for b_idx in range(15):
        lo, hi = bins[b_idx], bins[b_idx + 1]
        mask = (probs >= lo) & (probs <= hi if b_idx == 14 else probs < hi)
        if mask.any():
            ece += (float(mask.sum()) / max(n, 1)) * abs(float(y_true[mask].mean()) - float(probs[mask].mean()))
    return round(float(ece), 4)


def _temp_scale(y_val: np.ndarray, p_val: np.ndarray, p_test: np.ndarray) -> np.ndarray:
    eps = 1e-6
    lv = np.log(np.clip(p_val, eps, 1 - eps) / (1.0 - np.clip(p_val, eps, 1 - eps)))
    lt = np.log(np.clip(p_test, eps, 1 - eps) / (1.0 - np.clip(p_test, eps, 1 - eps)))
    lr = LogisticRegression(C=10.0).fit(lv.reshape(-1, 1), y_val)
    return lr.predict_proba(lt.reshape(-1, 1))[:, 1]


def _news2_total(df: pd.DataFrame) -> np.ndarray:
    rr = df["resprate"].fillna(18.0).to_numpy()
    o2 = df["o2sat"].fillna(98.0).to_numpy()
    sbp = df["sbp"].fillna(120.0).to_numpy()
    hr = df["heartrate"].fillna(80.0).to_numpy()
    temp_c = (df["temperature_f"].fillna(98.6).to_numpy() - 32.0) * (5.0 / 9.0)
    sc = np.zeros(len(df), dtype=float)
    sc += np.where((rr <= 8) | (rr >= 25), 3, np.where((rr >= 21) & (rr <= 24), 2, np.where((rr >= 9) & (rr <= 11), 1, 0)))
    sc += np.where(o2 <= 91, 3, np.where(o2 <= 93, 2, np.where(o2 <= 95, 1, 0)))
    sc += np.where((sbp <= 90) | (sbp >= 220), 3, np.where(sbp <= 100, 2, np.where(sbp <= 110, 1, 0)))
    sc += np.where((hr <= 40) | (hr >= 131), 3, np.where(hr >= 111, 2, np.where(((hr >= 41) & (hr <= 50)) | ((hr >= 91) & (hr <= 110)), 1, 0)))
    sc += np.where(temp_c <= 35.0, 3, np.where(temp_c > 39.0, 2, np.where((temp_c <= 36.0) | (temp_c > 38.0), 1, 0)))
    return sc


def evaluate_nhamcs_waittime(features_parquet: Path, output_dir: Path, threshold_min: float = 60.0, seed: int = 42) -> dict[str, Any]:
    df = pd.read_parquet(features_parquet)
    df = df[df["waittime_true_min"].notna() & (df["waittime_true_min"] >= 0.0)].copy().reset_index(drop=True)
    df["wait_gt_thr"] = (df["waittime_true_min"] > threshold_min).astype(int)

    tr = df[df["split"] == "train"].reset_index(drop=True)
    va = df[df["split"] == "val"].reset_index(drop=True)
    te = df[df["split"] == "test"].reset_index(drop=True)

    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM_COLS),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="MISSING")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CAT_COLS),
    ])
    X_tr, X_va, X_te = prep.fit_transform(tr[NUM_COLS + CAT_COLS]), prep.transform(va[NUM_COLS + CAT_COLS]), prep.transform(te[NUM_COLS + CAT_COLS])

    y_tr_bin, y_va_bin, y_te_bin = tr["wait_gt_thr"].to_numpy(), va["wait_gt_thr"].to_numpy(), te["wait_gt_thr"].to_numpy()
    y_tr_reg, y_te_reg = np.clip(tr["waittime_true_min"].to_numpy(dtype=float), 0.5, 1440.0), te["waittime_true_min"].to_numpy(dtype=float)

    preds: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    # 1. NEWS2 Bedside
    n2_tr, n2_va, n2_te = _news2_total(tr).reshape(-1, 1), _news2_total(va).reshape(-1, 1), _news2_total(te).reshape(-1, 1)
    c_n2 = LogisticRegression().fit(n2_tr, y_tr_bin)
    r_n2 = Ridge(alpha=1.0).fit(n2_tr, y_tr_reg)
    preds["NEWS2_RCP2017_Bedside"] = (c_n2.predict_proba(n2_va)[:, 1], c_n2.predict_proba(n2_te)[:, 1], np.clip(r_n2.predict(n2_te), 0.0, 1440.0))

    # 2. ESI 5-Level Only
    esi_enc = Pipeline([("imp", SimpleImputer(strategy="constant", fill_value=3)), ("ohe", OneHotEncoder(categories=[[1, 2, 3, 4, 5]], handle_unknown="ignore", sparse_output=False))])
    E_tr, E_va, E_te = esi_enc.fit_transform(tr[["acuity"]]), esi_enc.transform(va[["acuity"]]), esi_enc.transform(te[["acuity"]])
    c_e = LogisticRegression().fit(E_tr, y_tr_bin)
    r_e = Ridge(alpha=1.0).fit(E_tr, y_tr_reg)
    preds["ESI_5Level_TriageOnly"] = (c_e.predict_proba(E_va)[:, 1], c_e.predict_proba(E_te)[:, 1], np.clip(r_e.predict(E_te), 0.0, 1440.0))

    # 3. Log-Gamma GLM (regularized fallback if singular)
    Xc_tr, Xc_va, Xc_te = sm.add_constant(X_tr, has_constant="add"), sm.add_constant(X_va, has_constant="add"), sm.add_constant(X_te, has_constant="add")
    glm = sm.GLM(y_tr_reg, Xc_tr, family=sm.families.Gamma(link=sm.families.links.Log())).fit_regularized(alpha=0.005, L1_wt=0.0)
    g_tr, g_va, g_te = np.clip(glm.predict(Xc_tr), 0.5, 1440.0), np.clip(glm.predict(Xc_va), 0.5, 1440.0), np.clip(glm.predict(Xc_te), 0.5, 1440.0)
    c_glm = LogisticRegression().fit(np.log(g_tr).reshape(-1, 1), y_tr_bin)
    preds["Log_Gamma_GLM"] = (c_glm.predict_proba(np.log(g_va).reshape(-1, 1))[:, 1], c_glm.predict_proba(np.log(g_te).reshape(-1, 1))[:, 1], g_te)

    # 4. LightGBM
    lgbm_c = lgb.LGBMClassifier(n_estimators=240, learning_rate=0.04, num_leaves=31, random_state=seed, verbose=-1).fit(X_tr, y_tr_bin)
    lgbm_r = lgb.LGBMRegressor(objective="gamma", n_estimators=240, learning_rate=0.04, num_leaves=31, random_state=seed, verbose=-1).fit(X_tr, y_tr_reg)
    preds["LightGBM_Gamma"] = (lgbm_c.predict_proba(X_va)[:, 1], lgbm_c.predict_proba(X_te)[:, 1], np.clip(lgbm_r.predict(X_te), 0.0, 1440.0))

    # 5. XGBoost
    xgb_c = xgb.XGBClassifier(n_estimators=220, learning_rate=0.04, max_depth=5, subsample=0.85, random_state=seed, eval_metric="logloss").fit(X_tr, y_tr_bin)
    xgb_r = xgb.XGBRegressor(n_estimators=220, learning_rate=0.04, max_depth=5, subsample=0.85, objective="reg:gamma", random_state=seed).fit(X_tr, y_tr_reg)
    preds["XGBoost_Gamma"] = (xgb_c.predict_proba(X_va)[:, 1], xgb_c.predict_proba(X_te)[:, 1], np.clip(xgb_r.predict(X_te), 0.0, 1440.0))

    # 6. CatBoost Native Text (Chief Complaint RFV1 + Tabular)
    cb_cols = NUM_COLS + CAT_COLS + [TEXT_COL]

    def _prep_cb(frame: pd.DataFrame) -> pd.DataFrame:
        out = frame[cb_cols].copy()
        for c in CAT_COLS:
            out[c] = out[c].fillna("MISSING").astype(str)
        out[TEXT_COL] = out[TEXT_COL].fillna("unknown").astype(str)
        return out

    cb_va, cb_te = Pool(_prep_cb(va), cat_features=CAT_COLS, text_features=[TEXT_COL]), Pool(_prep_cb(te), cat_features=CAT_COLS, text_features=[TEXT_COL])
    cb_c = CatBoostClassifier(iterations=300, depth=6, learning_rate=0.05, random_seed=seed, verbose=0).fit(Pool(_prep_cb(tr), label=y_tr_bin, cat_features=CAT_COLS, text_features=[TEXT_COL]))
    cb_r = CatBoostRegressor(iterations=300, depth=6, learning_rate=0.05, loss_function="RMSE", random_seed=seed, verbose=0).fit(Pool(_prep_cb(tr), label=y_tr_reg, cat_features=CAT_COLS, text_features=[TEXT_COL]))
    preds["CatBoost_NativeText"] = (cb_c.predict_proba(cb_va)[:, 1], cb_c.predict_proba(cb_te)[:, 1], np.clip(cb_r.predict(cb_te), 0.0, 1440.0))

    rows = []
    for name, (pv, pt, wr) in preds.items():
        pt_cal = _temp_scale(y_va_bin, pv, pt)
        acc = float(((pt_cal >= 0.5).astype(int) == y_te_bin).mean())
        brier_cal = float(brier_score_loss(y_te_bin, pt_cal))
        aa = round(50.0 * (1.0 + acc - brier_cal), 2)
        rows.append({
            "model": name,
            "auroc_wait_gt_60m": round(float(roc_auc_score(y_te_bin, pt)), 4),
            "pr_auc_wait_gt_60m": round(float(average_precision_score(y_te_bin, pt)), 4),
            "brier_raw": round(float(brier_score_loss(y_te_bin, pt)), 4),
            "brier_cal": round(brier_cal, 4),
            "ece_15bin_cal": _compute_ece_15bin(y_te_bin, pt_cal),
            "aa_decision_score": aa,
            "mae_wait_min": round(float(mean_absolute_error(y_te_reg, wr)), 2),
            "rmse_wait_min": round(float(root_mean_squared_error(y_te_reg, wr)), 2),
        })

    res_df = pd.DataFrame(rows).sort_values(["auroc_wait_gt_60m", "aa_decision_score"], ascending=[False, False]).reset_index(drop=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(output_dir / "waittime_benchmark.csv", index=False)

    summary = {
        "n_valid_waittime_total": int(len(df)),
        "split_counts": {"train": len(tr), "val": len(va), "test": len(te)},
        "threshold_minutes": threshold_min,
        "test_wait_gt_60m_prevalence": round(float(y_te_bin.mean()), 4),
        "test_mean_wait_min": round(float(y_te_reg.mean()), 2),
        "test_median_wait_min": round(float(np.median(y_te_reg)), 2),
        "leaderboard": rows,
    }
    (output_dir / "waittime_benchmark.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="CDC NHAMCS 2022 Real Wait-Time Benchmark")
    parser.add_argument("--features-parquet", type=str, default="data/processed/nhamcs_2022_ed/nhamcs_2022_benchmark_features.parquet")
    parser.add_argument("--output-dir", type=str, default="artifacts/nhamcs_2022_calibrated_run")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    summary = evaluate_nhamcs_waittime(Path(args.features_parquet), Path(args.output_dir), seed=args.seed)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
