"""
eval_isfahan_143k.py
--------------------
Direct 143k-stay clinical evaluation on Isfahan Teaching Hospital ED EHR
(`DischargeFromED == 0`: Inpatient Admission AND `ResidentDay >= 1`: Multi-Day Stay),
comparing leak-free triage features + engineered physiology ratios across
CatBoost_NativeText, LightGBM, XGBoost, Logistic_Regression, and TriageGrade_Baseline.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

_spec = importlib.util.spec_from_file_location("_eval04", _THIS_DIR / "04_evaluate_tripod_ai.py")
assert _spec is not None and _spec.loader is not None
_eval04 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_eval04)
delong_roc_test_non_nested = _eval04.delong_roc_test_non_nested


def _add_triage_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    sbp = pd.to_numeric(out["sbp"], errors="coerce")
    dbp = pd.to_numeric(out["dbp"], errors="coerce")
    hr = pd.to_numeric(out["heartrate"], errors="coerce")
    map_est = (sbp + 2.0 * dbp) / 3.0
    out["shock_index"] = np.where((hr > 0) & (sbp > 20), hr / sbp, np.nan)
    out["modified_shock_index"] = np.where((hr > 0) & (map_est > 20), hr / map_est, np.nan)
    out["pulse_pressure"] = np.where(sbp.notna() & dbp.notna(), sbp - dbp, np.nan)
    return out


def _ece_15bin(y_true: np.ndarray, probs: np.ndarray) -> float:
    bins = np.linspace(0.0, 1.0, 16)
    ece = 0.0
    n = max(1, len(y_true))
    for i in range(15):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == 14 else probs < hi)
        if mask.any():
            ece += (float(mask.sum()) / n) * abs(float(y_true[mask].mean()) - float(probs[mask].mean()))
    return float(ece)


def _platt_calibrate(y_val: np.ndarray, p_val: np.ndarray, p_test: np.ndarray) -> np.ndarray:
    eps = 1e-6
    lv = np.log(np.clip(p_val, eps, 1 - eps) / (1 - np.clip(p_val, eps, 1 - eps))).reshape(-1, 1)
    lt = np.log(np.clip(p_test, eps, 1 - eps) / (1 - np.clip(p_test, eps, 1 - eps))).reshape(-1, 1)
    lr = LogisticRegression(C=1e4, max_iter=500)
    lr.fit(lv, y_val.astype(int))
    return lr.predict_proba(lt)[:, 1]


def evaluate_target(df: pd.DataFrame, target_col: str, seed: int = 42) -> tuple[pd.DataFrame, dict[str, Any]]:
    work = _add_triage_features(df)
    num_cols = [
        "acuity", "age_years", "temperature_f", "heartrate", "resprate", "o2sat", "sbp", "dbp",
        "pain_numeric", "has_missing_vitals", "critical_status", "need_fast_execute", "stupor_status",
        "arrival_hour", "arrival_dow", "arrival_month", "diurnal_volume",
        "shock_index", "modified_shock_index", "pulse_pressure",
    ]
    cat_cols = ["gender", "arrival_transport"]
    text_col = "chiefcomplaint"

    tr = work[work["split"] == "train"].reset_index(drop=True)
    va = work[work["split"] == "val"].reset_index(drop=True)
    te = work[work["split"] == "test"].reset_index(drop=True)

    y_tr = tr[target_col].to_numpy(dtype=int)
    y_va = va[target_col].to_numpy(dtype=int)
    y_te = te[target_col].to_numpy(dtype=int)

    preds: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}

    # 1. TriageGrade Baseline
    t0 = time.perf_counter()
    triage_lr = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("lr", LogisticRegression(max_iter=500)),
    ])
    triage_lr.fit(tr[["acuity"]], y_tr)
    p_va = triage_lr.predict_proba(va[["acuity"]])[:, 1]
    p_te = triage_lr.predict_proba(te[["acuity"]])[:, 1]
    lat = (time.perf_counter() - t0) * 1000.0 / max(1, len(te))
    preds["TriageGrade_Only"] = (p_va, p_te, lat)

    # 2. Logistic Regression + TF-IDF ChiefComplaint
    t0 = time.perf_counter()
    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("txt", TfidfVectorizer(max_features=300, ngram_range=(1, 2)), text_col),
    ])
    X_tr = prep.fit_transform(tr[num_cols + cat_cols + [text_col]].assign(**{text_col: tr[text_col].fillna("")}))
    X_va = prep.transform(va[num_cols + cat_cols + [text_col]].assign(**{text_col: va[text_col].fillna("")}))
    X_te = prep.transform(te[num_cols + cat_cols + [text_col]].assign(**{text_col: te[text_col].fillna("")}))

    lr_clf = LogisticRegression(max_iter=600, C=1.0)
    lr_clf.fit(X_tr, y_tr)
    lat = (time.perf_counter() - t0) * 1000.0 / max(1, len(te))
    preds["Logistic_TFIDF_Baseline"] = (lr_clf.predict_proba(X_va)[:, 1], lr_clf.predict_proba(X_te)[:, 1], lat)

    # 3. LightGBM
    t0 = time.perf_counter()
    lgb_clf = lgb.LGBMClassifier(
        n_estimators=450, learning_rate=0.05, num_leaves=63, subsample_for_bin=50000,
        random_state=seed, n_jobs=-1, verbose=-1
    )
    lgb_clf.fit(X_tr, y_tr)
    lat = (time.perf_counter() - t0) * 1000.0 / max(1, len(te))
    preds["LightGBM_Triage"] = (lgb_clf.predict_proba(X_va)[:, 1], lgb_clf.predict_proba(X_te)[:, 1], lat)

    # 4. XGBoost
    t0 = time.perf_counter()
    xgb_clf = xgb.XGBClassifier(
        n_estimators=450, learning_rate=0.05, max_depth=6, subsample=0.85, colsample_bytree=0.85,
        tree_method="hist", eval_metric="logloss", random_state=seed, n_jobs=-1
    )
    xgb_clf.fit(X_tr, y_tr)
    lat = (time.perf_counter() - t0) * 1000.0 / max(1, len(te))
    preds["XGBoost_Triage"] = (xgb_clf.predict_proba(X_va)[:, 1], xgb_clf.predict_proba(X_te)[:, 1], lat)

    # 5. CatBoost NativeText
    t0 = time.perf_counter()
    cb_cols = num_cols + cat_cols + [text_col]
    tr_cb = tr[cb_cols].copy()
    va_cb = va[cb_cols].copy()
    te_cb = te[cb_cols].copy()
    for c in cat_cols:
        tr_cb[c] = tr_cb[c].fillna("UNKNOWN").astype(str)
        va_cb[c] = va_cb[c].fillna("UNKNOWN").astype(str)
        te_cb[c] = te_cb[c].fillna("UNKNOWN").astype(str)
    tr_cb[text_col] = tr_cb[text_col].fillna("none").astype(str).replace("", "none")
    va_cb[text_col] = va_cb[text_col].fillna("none").astype(str).replace("", "none")
    te_cb[text_col] = te_cb[text_col].fillna("none").astype(str).replace("", "none")

    pool_tr = Pool(tr_cb, y_tr, cat_features=cat_cols, text_features=[text_col])
    pool_va = Pool(va_cb, y_va, cat_features=cat_cols, text_features=[text_col])
    pool_te = Pool(te_cb, cat_features=cat_cols, text_features=[text_col])

    cb = CatBoostClassifier(
        iterations=600, learning_rate=0.06, depth=6, random_seed=seed, verbose=False, early_stopping_rounds=50
    )
    cb.fit(pool_tr, eval_set=pool_va)
    lat = (time.perf_counter() - t0) * 1000.0 / max(1, len(te))
    preds["CatBoost_NativeText"] = (cb.predict_proba(pool_va)[:, 1], cb.predict_proba(pool_te)[:, 1], lat)

    rows = []
    for name, (pv, pt, lat) in preds.items():
        pt_cal = _platt_calibrate(y_va, pv, pt)
        auroc = float(roc_auc_score(y_te, pt))
        prauc = float(average_precision_score(y_te, pt))
        brier_r = float(brier_score_loss(y_te, np.clip(pt, 0, 1)))
        brier_c = float(brier_score_loss(y_te, np.clip(pt_cal, 0, 1)))
        ece_c = _ece_15bin(y_te, pt_cal)
        acc = float(((pt_cal >= 0.5).astype(int) == y_te).mean())
        aa_score = round(50.0 * (1.0 + acc - brier_c), 2)
        rows.append(
            {
                "target": target_col,
                "model": name,
                "n_train": len(tr),
                "n_val": len(va),
                "n_test": len(te),
                "test_prevalence": round(float(y_te.mean()), 4),
                "auroc": round(auroc, 4),
                "pr_auc": round(prauc, 4),
                "brier_raw": round(brier_r, 4),
                "brier_cal": round(brier_c, 4),
                "ece_15bin_cal": round(ece_c, 4),
                "aa_decision_score": aa_score,
                "train_plus_infer_ms_per_test": round(lat, 4),
            }
        )

    delong = delong_roc_test_non_nested(
        y_te,
        preds["TriageGrade_Only"][1],
        preds["CatBoost_NativeText"][1],
    )
    summary = {
        "target": target_col,
        "n_train": len(tr),
        "n_val": len(va),
        "n_test": len(te),
        "test_prevalence": round(float(y_te.mean()), 4),
        "delong_catboost_vs_triage_only": delong,
    }
    return pd.DataFrame(rows).sort_values("auroc", ascending=False).reset_index(drop=True), summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 143k Isfahan ED cohort on Inpatient Admission & Multi-Day Stay")
    parser.add_argument("--features-parquet", type=str, default="data/processed/isfahan_143k_ed/isfahan_143k_benchmark_features.parquet")
    parser.add_argument("--output-dir", type=str, default="artifacts/isfahan_143k_run")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = pd.read_parquet(args.features_parquet)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df_adm, sum_adm = evaluate_target(df, "admitted_from_ed", seed=args.seed)
    df_los, sum_los = evaluate_target(df, "exceeds_4hr", seed=args.seed)

    all_df = pd.concat([df_adm, df_los], ignore_index=True)
    all_df.to_csv(out_dir / "isfahan_143k_benchmark.csv", index=False)
    payload = {
        "status": "ok",
        "dataset": "Isfahan_Teaching_Hospital_ED_2017_2022",
        "splits": df["split"].value_counts().to_dict(),
        "targets": {
            "admitted_from_ed": sum_adm,
            "multi_day_stay_resident_day_ge_1": sum_los,
        },
        "results": all_df.to_dict("records"),
    }
    (out_dir / "isfahan_143k_benchmark.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
