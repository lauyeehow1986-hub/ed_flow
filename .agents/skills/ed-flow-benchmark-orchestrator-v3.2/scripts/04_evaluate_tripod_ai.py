"""
04_evaluate_tripod_ai.py
------------------------
Publication-grade evaluation suite (v3.2) aligned with TRIPOD+AI (BMJ 2024) and
Artificial Analysis Decision Index v2.1.

Supports unified merged runs combining:
  - Traditional Operational Heuristics (RA, 95P, ES, LES, HOL, QLs, Q-Lasso)
  - Analytical Queueing (Erlang-C, Erlang-A, Erlang-R MOL)
  - Classical Clinical Scores & Biostatistics (NEWS2, ESI, Log-Gamma GLM, GAM, Fine-Gray)
  - Multivariate VAR & Zero-Shot TSFMs (TimesFM 3.0, Chronos-2)
  - 10-Paradigm ML/Survival/DES + 13 Multi-Architecture System-1 Decision Models & Cascades
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

if sys.platform == "win32":
    sys.modules.setdefault("cvxopt", None)  # type: ignore[assignment]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from scipy.stats import chi2, norm, t as student_t
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    roc_auc_score,
    root_mean_squared_error,
)


def _read_table(directory: Path, stem: str, required: bool = True) -> pd.DataFrame:
    pq = directory / f"{stem}.parquet"
    cs = directory / f"{stem}.csv"
    if pq.exists():
        try:
            return pd.read_parquet(pq)
        except Exception:
            if cs.exists():
                return pd.read_csv(cs)
            raise
    if cs.exists():
        return pd.read_csv(cs)
    if required:
        raise FileNotFoundError(f"Neither {pq} nor {cs} exists.")
    return pd.DataFrame()


def _df_to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "_None_"
    try:
        return df.to_markdown(index=False)
    except Exception:
        cols = [str(c) for c in df.columns]
        header = "| " + " | ".join(cols) + " |"
        sep = "| " + " | ".join(["---"] * len(cols)) + " |"
        body = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
        return "\n".join([header, sep] + body)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece, n = 0.0, len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= lo) & (y_prob < hi if hi < 1.0 else y_prob <= hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return float(ece)


def compute_aa_decision_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    yt, yp = np.asarray(y_true, dtype=int), np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    return float(50.0 * (1.0 + float(accuracy_score(yt, (yp >= 0.5).astype(int))) - float(brier_score_loss(yt, yp))))


def compute_all_pass_visit_consistency(
    y_exceeds_4hr: np.ndarray, prob_4hr: np.ndarray, y_requires_med: np.ndarray,
    prob_med: np.ndarray, y_dispo: np.ndarray, pred_dispo: np.ndarray,
) -> float:
    c1 = (np.asarray(prob_4hr) >= 0.5).astype(int) == np.asarray(y_exceeds_4hr, dtype=int)
    c2 = (np.asarray(prob_med) >= 0.5).astype(int) == np.asarray(y_requires_med, dtype=int)
    c3 = np.asarray(pred_dispo).astype(str) == np.asarray(y_dispo).astype(str)
    return float(np.mean(c1 & c2 & c3))


def fit_temperature_scaling(y_val: np.ndarray, p_val: np.ndarray) -> float:
    z = logit(np.clip(p_val, 1e-6, 1.0 - 1e-6))
    return float(
        minimize_scalar(
            lambda t: float(-np.mean(y_val * np.log(np.clip(expit(z / t), 1e-7, 1.0 - 1e-7)) + (1.0 - y_val) * np.log(1.0 - np.clip(expit(z / t), 1e-7, 1.0 - 1e-7)))),
            bounds=(0.15, 10.0),
            method="bounded",
        ).x
    )


def apply_temperature(p: np.ndarray, temp: float) -> np.ndarray:
    return expit(logit(np.clip(p, 1e-6, 1.0 - 1e-6)) / temp)


def _compute_midrank(x: np.ndarray) -> np.ndarray:
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t_ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t_ranks[i:k] = 0.5 * (i + k - 1) + 1.0
        i = k
    out = np.empty(n, dtype=float)
    out[j] = t_ranks
    return out


def delong_roc_test_non_nested(y_true: np.ndarray, prob_a: np.ndarray, prob_b: np.ndarray) -> dict[str, float]:
    y = np.asarray(y_true, dtype=int)
    order = np.argsort(-y)
    y_s = y[order]
    m, n = int(y_s.sum()), len(y_s) - int(y_s.sum())
    if m < 2 or n < 2:
        return {"auc_a": np.nan, "auc_b": np.nan, "diff_b_minus_a": np.nan, "z_stat": np.nan, "p_value": np.nan}
    preds = np.vstack([np.asarray(prob_a)[order], np.asarray(prob_b)[order]])
    tx, ty, tz = np.empty((2, m)), np.empty((2, n)), np.empty((2, m + n))
    for r in range(2):
        tx[r], ty[r], tz[r] = _compute_midrank(preds[r, :m]), _compute_midrank(preds[r, m:]), _compute_midrank(preds[r, :])
    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    cov = np.cov((tz[:, :m] - tx) / n) / m + np.cov(1.0 - (tz[:, m:] - ty) / m) / n
    diff = float(aucs[1] - aucs[0])
    z_stat = diff / math.sqrt(max(float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1]), 1e-15))
    return {"auc_a": round(float(aucs[0]), 4), "auc_b": round(float(aucs[1]), 4), "diff_b_minus_a": round(diff, 4), "z_stat": round(z_stat, 4), "p_value": round(float(2.0 * norm.sf(abs(z_stat))), 6)}


def nested_lrt_and_wald_test(y_true: np.ndarray, prob_base: np.ndarray, prob_added_marker: np.ndarray) -> dict[str, float]:
    y = np.asarray(y_true, dtype=float)
    z_base, z_add = logit(np.clip(prob_base, 1e-6, 1.0 - 1e-6)), logit(np.clip(prob_added_marker, 1e-6, 1.0 - 1e-6))
    m0 = sm.Logit(y, sm.add_constant(z_base, has_constant="add")).fit(disp=False)
    if np.std(z_add) < 1e-10:
        return {"ll_base": round(float(m0.llf), 3), "ll_full": round(float(m0.llf), 3), "lrt_chi2_df1": 0.0, "lrt_p_value": 1.0, "added_marker_coef": 0.0, "wald_z": 0.0, "wald_p_value": 1.0}
    m1 = sm.Logit(y, sm.add_constant(np.column_stack([z_base, z_add]), has_constant="add")).fit(disp=False)
    lrt_stat = max(0.0, float(2.0 * (m1.llf - m0.llf)))
    return {"ll_base": round(float(m0.llf), 3), "ll_full": round(float(m1.llf), 3), "lrt_chi2_df1": round(lrt_stat, 4), "lrt_p_value": round(float(chi2.sf(lrt_stat, df=1)), 6), "added_marker_coef": round(float(m1.params[2]), 4), "wald_z": round(float(m1.tvalues[2]), 4), "wald_p_value": round(float(m1.pvalues[2]), 6)}


def modified_diebold_mariano_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, loss: str = "mse", h: int = 1) -> dict[str, float]:
    e_a, e_b = np.asarray(y_true, dtype=float) - np.asarray(pred_a, dtype=float), np.asarray(y_true, dtype=float) - np.asarray(pred_b, dtype=float)
    d = (e_a**2 - e_b**2) if loss == "mse" else (np.abs(e_a) - np.abs(e_b))
    n, d_mean, var_d = len(d), float(np.mean(d)), float(np.var(d, ddof=1))
    for k in range(1, h):
        var_d += 2.0 * (1.0 - k / h) * float(np.mean((d[k:] - d_mean) * (d[:-k] - d_mean)))
    dm_hln = (d_mean / math.sqrt(max(var_d, 1e-12) / n)) * math.sqrt((n + 1.0 - 2.0 * h + (h * (h - 1.0) / n)) / n)
    return {"loss": loss, "mean_loss_diff_a_minus_b": round(d_mean, 4), "dm_hln_stat": round(dm_hln, 4), "p_value": round(float(2.0 * student_t.sf(abs(dm_hln), df=max(n - 1, 1))), 6)}


def compute_decision_curve(y_true: np.ndarray, y_prob: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    n = len(y_true)
    return np.array([(float(np.sum((y_prob >= pt) & (y_true == 1))) / n) - (float(np.sum((y_prob >= pt) & (y_true == 0))) / n) * (pt / (1.0 - pt)) for pt in thresholds])


def compute_subgroup_fairness_table(test_df: pd.DataFrame, model_name: str, p_cal: np.ndarray) -> pd.DataFrame:
    df = test_df.copy()
    df["_p"] = p_cal
    if "acuity" in df.columns:
        df["_acuity_str"] = df["acuity"].apply(lambda v: f"ESI_{int(v)}" if pd.notna(v) else "ESI_MISSING")
    if "has_missing_vitals" in df.columns:
        df["_missing_str"] = df["has_missing_vitals"].apply(lambda v: "MissingVitals" if int(v) == 1 else "CompleteVitals")
    rows = []
    for axis, col in [("ESI_Acuity", "_acuity_str"), ("Sex", "gender"), ("Arrival_Transport", "arrival_transport"), ("Vitals_Completeness", "_missing_str")]:
        if col not in df.columns:
            continue
        for grp, sub in df.groupby(col):
            if len(sub) < 10:
                continue
            yt, yp = sub["y_exceeds_4hr"].to_numpy(dtype=int), sub["_p"].to_numpy(dtype=float)
            pos = yt == 1
            rows.append({
                "model": model_name, "axis": axis, "subgroup": str(grp), "n": len(sub),
                "prevalence_gt4h": round(float(yt.mean()), 4),
                "auroc": round(float(roc_auc_score(yt, yp)), 4) if len(np.unique(yt)) == 2 else np.nan,
                "ece_15bin": round(compute_ece(yt, yp), 4),
                "aa_decision_score": round(compute_aa_decision_score(yt, yp), 2),
                "fnr_gt4h": round(float(np.mean(yp[pos] < 0.5)), 4) if pos.any() else np.nan,
                "high_conf_error_rate": round(float(np.mean(((yp >= 0.8) & (yt == 0)) | ((yp <= 0.2) & (yt == 1)))), 4),
            })
    return pd.DataFrame(rows)


def plot_calibration_curves(y_test: np.ndarray, probs_raw: dict[str, np.ndarray], probs_cal: dict[str, np.ndarray], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    bins = np.linspace(0.0, 1.0, 11)
    for ax, title, p_dict in [(axes[0], "Pre-Calibration", probs_raw), (axes[1], "Post-Temperature Scaling", probs_cal)]:
        ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Perfect")
        for name, p in p_dict.items():
            xs, ys = [], []
            for lo, hi in zip(bins[:-1], bins[1:]):
                m = (p >= lo) & (p < hi if hi < 1.0 else p <= hi)
                if m.sum() >= 5:
                    xs.append(float(p[m].mean()))
                    ys.append(float(y_test[m].mean()))
            if xs:
                ax.plot(xs, ys, marker="o", lw=1.6, label=f"{name} (ECE={compute_ece(y_test, p):.3f})")
        ax.set_title(title)
        ax.set_xlabel("Mean Predicted Probability (>4h Stay)")
        ax.set_ylabel("Observed Fraction (>4h Stay)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_error_by_congestion_decile(test_df: pd.DataFrame, model_names: list[str], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    deciles = sorted(test_df["congestion_decile"].dropna().unique())
    for m in model_names:
        ax.plot(deciles, [mean_absolute_error(test_df.loc[test_df["congestion_decile"] == d, "y_los_min"], test_df.loc[test_df["congestion_decile"] == d, f"los__{m}"]) for d in deciles], marker="o", lw=1.8, label=m)
    ax.axvspan(9.5, 10.3, color="red", alpha=0.10, label="Top-Decile Surge")
    ax.set_title("LOS MAE (min) Across ED Congestion Deciles")
    ax.set_xlabel("Queue Congestion Decile (1 = Quiet, 10 = Surge)")
    ax.set_ylabel("MAE (minutes)")
    ax.set_xticks(deciles)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_decision_curves(y_test: np.ndarray, probs_cal: dict[str, np.ndarray], out_path: Path) -> None:
    pts, prev = np.linspace(0.05, 0.80, 76), float(np.mean(y_test))
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(pts, prev - (1.0 - prev) * (pts / (1.0 - pts)), "k:", lw=1.4, label="Treat All")
    ax.axhline(0.0, color="gray", linestyle="--", lw=1.2, label="Treat None")
    for name, p in probs_cal.items():
        ax.plot(pts, compute_decision_curve(y_test, p, pts), lw=1.8, label=name)
    ax.set_ylim(-0.05, max(prev + 0.05, 0.45))
    ax.set_title("Decision Curve Analysis: Net Benefit (>4h ED Stay Escalation)")
    ax.set_xlabel("Threshold Probability (p_t)")
    ax.set_ylabel("Clinical Net Benefit")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_pareto_frontier(summary_df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12.5, 6.8))
    sub = summary_df[summary_df["latency_ms"] > 0].copy()
    sub["log_x"] = np.log10(np.clip(sub["latency_ms"].to_numpy(dtype=float), 1e-3, None))
    sub = sub.sort_values(["log_x", "aa_decision_score"]).reset_index(drop=True)

    for safe_flag, marker, color, lbl in [(True, "o", "#1b7837", "On-Prem PHI-Safe"), (False, "^", "#d95f02", "Hosted External API")]:
        g = sub[sub["on_prem_phi_safe"] == safe_flag]
        if g.empty:
            continue
        ax.scatter(g["latency_ms"], g["aa_decision_score"], s=72, marker=marker, color=color, alpha=0.88, label=lbl, zorder=3)

    x_min, x_max = float(sub["log_x"].min()) - 0.35, float(sub["log_x"].max()) + 0.55
    y_min, y_max = float(sub["aa_decision_score"].min()) - 4.0, float(sub["aa_decision_score"].max()) + 4.5
    x_span = max(x_max - x_min, 1e-3)
    y_span = max(y_max - y_min, 1e-3)

    placed_boxes: list[tuple[float, float, float, float]] = []
    candidate_offsets = [
        (0.03, 0.03), (0.03, -0.045), (-0.04, 0.05), (-0.04, -0.06),
        (0.06, 0.07), (0.06, -0.08), (-0.12, 0.08), (-0.12, -0.09),
        (0.01, 0.11), (0.01, -0.12), (0.10, 0.13), (0.10, -0.14),
        (-0.18, 0.14), (-0.18, -0.15), (0.14, 0.18), (0.14, -0.19),
    ]
    for row in sub.itertuples():
        nx = (row.log_x - x_min) / x_span
        ny = (row.aa_decision_score - y_min) / y_span
        box_w = min(0.28, max(0.09, len(str(row.model)) * 0.0075))
        box_h = 0.034
        best_pos = (nx + 0.03, ny + 0.03)
        for dx, dy in candidate_offsets:
            cx = float(np.clip(nx + dx, 0.02, 0.98 - box_w))
            cy = float(np.clip(ny + dy, 0.03, 0.96 - box_h))
            overlaps = any(not (cx + box_w < bx or cx > bx + bw or cy + box_h < by or cy > by + bh) for bx, by, bw, bh in placed_boxes)
            if not overlaps:
                best_pos = (cx, cy)
                break
        placed_boxes.append((best_pos[0], best_pos[1], box_w, box_h))
        tx = 10 ** (x_min + best_pos[0] * x_span)
        ty = y_min + best_pos[1] * y_span
        ax.annotate(
            row.model,
            xy=(row.latency_ms, row.aa_decision_score),
            xytext=(tx, ty),
            fontsize=6.8,
            arrowprops={"arrowstyle": "-", "color": "#999999", "lw": 0.6, "alpha": 0.75},
            zorder=4,
        )

    ax.set_xscale("log")
    ax.set_xlim(10 ** x_min, 10 ** x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_title("Edge-to-Cloud Pareto Frontier: Latency vs. AA Decision Score")
    ax.set_xlabel("Median Inference Latency per Patient (ms, log scale)")
    ax.set_ylabel("AA Decision Score = 50 * (1 + Acc - Brier)")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="TRIPOD+AI & Decision Index Evaluation Suite (v3.2)")
    parser.add_argument("--input-dir", type=str, default="artifacts/benchmark_run")
    parser.add_argument("--report-dir", type=str, default="artifacts/tripod_report")
    args = parser.parse_args()

    in_dir, rep_dir = Path(args.input_dir), Path(args.report_dir)
    rep_dir.mkdir(parents=True, exist_ok=True)

    val_df = _read_table(in_dir, "val_predictions")
    test_df = _read_table(in_dir, "test_predictions")
    cqr_df = _read_table(in_dir, "cqr_intervals", required=False)
    native_int_df = _read_table(in_dir, "native_intervals", required=False)
    meta_by_model = {m["model"]: m for m in json.loads((in_dir / "model_metadata.json").read_text())}
    sym_audits = json.loads((in_dir / "symmetry_and_batch_audit.json").read_text()) if (in_dir / "symmetry_and_batch_audit.json").exists() else []
    casc_summary = json.loads((in_dir / "cascade_summary.json").read_text()) if (in_dir / "cascade_summary.json").exists() else {}
    policy_json = json.loads((in_dir / "counterfactual_policy.json").read_text()) if (in_dir / "counterfactual_policy.json").exists() else {}
    trad_track_b = json.loads((in_dir / "traditional_track_b_summary.json").read_text()) if (in_dir / "traditional_track_b_summary.json").exists() else {}

    model_names = [c.replace("prob4__", "") for c in test_df.columns if c.startswith("prob4__")]
    y_val = val_df["y_exceeds_4hr"].to_numpy(dtype=int)
    y_test = test_df["y_exceeds_4hr"].to_numpy(dtype=int)
    y_los = test_df["y_los_min"].to_numpy(dtype=float)
    surge_mask = (test_df["congestion_decile"] == 10).to_numpy() if "congestion_decile" in test_df.columns else np.zeros(len(test_df), dtype=bool)
    normal_mask = ~surge_mask

    rows, probs_raw_map, probs_cal_map = [], {}, {}
    for m in model_names:
        p_va = np.clip(val_df[f"prob4__{m}"].to_numpy(dtype=float), 1e-6, 1.0 - 1e-6)
        p_te = np.clip(test_df[f"prob4__{m}"].to_numpy(dtype=float), 1e-6, 1.0 - 1e-6)
        l_te = test_df[f"los__{m}"].to_numpy(dtype=float)
        temp = fit_temperature_scaling(y_val, p_va)
        p_te_cal = apply_temperature(p_te, temp)
        probs_raw_map[m], probs_cal_map[m] = p_te, p_te_cal
        all_pass = (
            round(
                compute_all_pass_visit_consistency(
                    y_test, p_te_cal, test_df["y_requires_med"].to_numpy(), test_df[f"probmed__{m}"].to_numpy(),
                    test_df["y_competing_dispo"].to_numpy(), test_df[f"dispo__{m}"].to_numpy(),
                ),
                4,
            )
            if (f"probmed__{m}" in test_df.columns and f"dispo__{m}" in test_df.columns and "y_requires_med" in test_df.columns)
            else np.nan
        )
        md = meta_by_model.get(m, {})
        rows.append({
            "model": m, "paradigm": md.get("paradigm", ""), "mode": md.get("implementation_mode", ""),
            "on_prem_phi_safe": bool(md.get("on_prem_phi_safe", True)),
            "auroc": round(float(roc_auc_score(y_test, p_te_cal)), 4),
            "pr_auc": round(float(average_precision_score(y_test, p_te_cal)), 4),
            "f1_0.5": round(float(f1_score(y_test, (p_te_cal >= 0.5).astype(int), zero_division=0)), 4),
            "brier_raw": round(float(brier_score_loss(y_test, p_te)), 4),
            "brier_cal": round(float(brier_score_loss(y_test, p_te_cal)), 4),
            "ece_raw": round(compute_ece(y_test, p_te), 4),
            "ece_cal": round(compute_ece(y_test, p_te_cal), 4),
            "aa_decision_score": round(compute_aa_decision_score(y_test, p_te_cal), 2),
            "all_pass_visit_acc": all_pass,
            "mae_all": round(float(mean_absolute_error(y_los, l_te)), 2),
            "rmse_all": round(float(root_mean_squared_error(y_los, l_te)), 2),
            "mae_normal": round(float(mean_absolute_error(y_los[normal_mask], l_te[normal_mask])), 2) if normal_mask.any() else np.nan,
            "mae_surge_d10": round(float(mean_absolute_error(y_los[surge_mask], l_te[surge_mask])), 2) if surge_mask.any() else np.nan,
            "net_benefit_0.30": round(float(compute_decision_curve(y_test, p_te_cal, np.array([0.30]))[0]), 4),
            "latency_ms": float(md.get("latency_ms_per_patient", 0.0)),
            "cost_usd_10k": float(md.get("estimated_cost_usd_per_10k", 0.0)),
        })

    summary_df = pd.DataFrame(rows).sort_values("aa_decision_score", ascending=False)
    summary_df.to_csv(rep_dir / "benchmark_summary.csv", index=False)

    interval_rows = []
    if not cqr_df.empty:
        cov_cqr = (cqr_df["y_true_los"] >= cqr_df["cqr_lower_90"]) & (cqr_df["y_true_los"] <= cqr_df["cqr_upper_90"])
        w_cqr, s_cqr = cqr_df["cqr_upper_90"] - cqr_df["cqr_lower_90"], cqr_df["congestion_decile"] == 10
        interval_rows.append({"method": f"MAPIE_CQR ({cqr_df['cqr_backend'].iloc[0]})", "nominal_coverage": 0.90, "empirical_coverage_all": round(float(cov_cqr.mean()), 4), "mean_width_min_all": round(float(w_cqr.mean()), 2), "empirical_coverage_surge_d10": round(float(cov_cqr[s_cqr].mean()), 4) if s_cqr.any() else None, "mean_width_min_surge_d10": round(float(w_cqr[s_cqr].mean()), 2) if s_cqr.any() else None})
    if not native_int_df.empty:
        for mod_name, grp in native_int_df.groupby("model"):
            cov, w, s_m = (grp["y_true_los"] >= grp["p10"]) & (grp["y_true_los"] <= grp["p90"]), grp["p90"] - grp["p10"], grp["congestion_decile"] == 10
            interval_rows.append({"method": f"Native_p10_p90 ({mod_name})", "nominal_coverage": 0.80, "empirical_coverage_all": round(float(cov.mean()), 4), "mean_width_min_all": round(float(w.mean()), 2), "empirical_coverage_surge_d10": round(float(cov[s_m].mean()), 4) if s_m.any() else None, "mean_width_min_surge_d10": round(float(w[s_m].mean()), 2) if s_m.any() else None})
    interval_df = pd.DataFrame(interval_rows)
    if not interval_df.empty:
        interval_df.to_csv(rep_dir / "interval_comparison.csv", index=False)

    fairness_targets = [m for m in ["Log_Gamma_GLM", "OpenJev_Qwen3_4B_Pointer", "Liquid_d1_2_Ultra", "Hybrid_Sys1_CQR_MDP"] if m in probs_cal_map]
    fairness_df = pd.concat([compute_subgroup_fairness_table(test_df, m, probs_cal_map[m]) for m in fairness_targets], ignore_index=True) if fairness_targets else pd.DataFrame()
    if not fairness_df.empty:
        fairness_df.to_csv(rep_dir / "subgroup_fairness.csv", index=False)

    stat_tests: dict[str, Any] = {}
    if {"Log_Gamma_GLM", "OpenJev_Qwen3_4B_Pointer"}.issubset(probs_cal_map):
        stat_tests["non_nested_delong_OpenJev4B_vs_LogGammaGLM"] = delong_roc_test_non_nested(y_test, probs_cal_map["Log_Gamma_GLM"], probs_cal_map["OpenJev_Qwen3_4B_Pointer"])
    if {"Jev_1.14_SystemOne", "OpenJev_Qwen3_4B_Pointer"}.issubset(probs_cal_map):
        stat_tests["non_nested_delong_OpenJev4B_vs_Jev114"] = delong_roc_test_non_nested(y_test, probs_cal_map["Jev_1.14_SystemOne"], probs_cal_map["OpenJev_Qwen3_4B_Pointer"])
    if {"Hybrid_NoSys1_Base", "OpenJev_Qwen3_4B_Pointer"}.issubset(probs_cal_map):
        stat_tests["nested_LRT_Wald_OpenJev4B_added_to_HybridBase"] = nested_lrt_and_wald_test(y_test, probs_cal_map["Hybrid_NoSys1_Base"], probs_cal_map["OpenJev_Qwen3_4B_Pointer"])
    if {"AR(1)", "Hybrid_Sys1_CQR_MDP"}.issubset(set(model_names)):
        stat_tests["modified_DM_MSE_all_AR1_vs_Hybrid"] = modified_diebold_mariano_test(y_los, test_df["los__AR(1)"], test_df["los__Hybrid_Sys1_CQR_MDP"], loss="mse", h=1)
    if {"Log_Gamma_GLM", "Hybrid_Sys1_CQR_MDP"}.issubset(set(model_names)):
        stat_tests["modified_DM_MSE_all_LogGammaGLM_vs_Hybrid"] = modified_diebold_mariano_test(y_los, test_df["los__Log_Gamma_GLM"], test_df["los__Hybrid_Sys1_CQR_MDP"], loss="mse", h=1)

    key_models = [
        m
        for m in [
            "NEWS2_RCP2017_Bedside",
            "Log_Gamma_GLM",
            "AR(1)",
            "CatBoost_NativeText",
            "Jev_1.14_SystemOne",
            "OpenJev_Qwen3_4B_Pointer",
            "Liquid_d1_2_Ultra",
            "Hybrid_Sys1_CQR_MDP",
        ]
        if m in probs_cal_map
    ]
    plot_calibration_curves(y_test, {k: probs_raw_map[k] for k in key_models}, {k: probs_cal_map[k] for k in key_models}, rep_dir / "calibration_curves.png")
    if "congestion_decile" in test_df.columns:
        plot_error_by_congestion_decile(test_df, key_models, rep_dir / "error_by_congestion_decile.png")
    plot_decision_curves(y_test, {k: probs_cal_map[k] for k in key_models}, rep_dir / "decision_curves.png")
    plot_pareto_frontier(summary_df, rep_dir / "pareto_latency_vs_decision_score.png")

    if sym_audits:
        (rep_dir / "symmetry_and_batch_audit.json").write_text(json.dumps(sym_audits, indent=2))
    (rep_dir / "tripod_ai_metrics.json").write_text(json.dumps({
        "n_val": len(val_df), "n_test": len(test_df), "interval_comparison": interval_rows,
        "symmetry_and_batch_audits": sym_audits, "tiered_cascade": casc_summary,
        "statistical_hypothesis_tests": stat_tests, "counterfactual_policy_and_ope": policy_json,
        "traditional_track_b_summary": trad_track_b,
    }, indent=2))

    md_sections = [
        "# Unified TRIPOD+AI & System-1 Decision Index ED Patient Flow Report (v3.2)",
        "",
        f"- **Test Cohort:** {len(test_df)} ED visits (`>4h` prevalence: {y_test.mean():.2%}) | **Total Models Evaluated:** {len(summary_df)}",
        "",
        "## 1. Unified Track A Leaderboard (Traditional Clinical/Biostat + ML/Survival + 13 System-1 & Hybrid)",
        "",
        _df_to_markdown(summary_df),
        "",
        "## 2. Uncertainty Intervals: MAPIE CQR vs. Liquid Native [p10, p90]",
        "",
        _df_to_markdown(interval_df),
        "",
        "## 3. AA-Symmetry Invariance & Cross-Question Batch Drift",
        "",
        _df_to_markdown(pd.DataFrame(sym_audits)),
        "",
        "## 4. 2-Stage Tiered Edge-to-Frontier Cascade",
        "",
        "```json",
        json.dumps(casc_summary, indent=2),
        "```",
        "",
        "## 5. Formal Statistical Hypothesis Tests (DeLong Non-Nested, LRT/Wald Nested, Modified DM)",
        "",
        "```json",
        json.dumps(stat_tests, indent=2),
        "```",
        "",
        "## 6. TRIPOD+AI Subgroup Fairness & Clinical Safety",
        "",
        _df_to_markdown(fairness_df),
    ]

    if trad_track_b:
        ops_tbl = pd.DataFrame(trad_track_b.get("operational_wait_heuristics_track_b", {}).get("metrics_table", []))
        md_sections.extend([
            "",
            "## 7. Track B Real-Time Operational Wait-Time Heuristics (RA, 95P, ES, LES, HOL, QLs, Q-Lasso)",
            "",
            _df_to_markdown(ops_tbl),
            "",
            "## 8. Track B Analytical Queueing (Erlang-C / Erlang-A / Erlang-R) & Multivariate VAR / TSFMs",
            "",
            "```json",
            json.dumps({
                "analytical_queueing_erlang_c_a_r": trad_track_b.get("analytical_queueing_erlang_c_a_r", {}),
                "multivariate_var_and_tsfm_track_b": trad_track_b.get("multivariate_var_and_tsfm_track_b", {}),
            }, indent=2),
            "```",
        ])

    (rep_dir / "tripod_ai_report.md").write_text("\n".join(md_sections))
    print(f"Unified TRIPOD+AI v3.2 report and figures written to: {rep_dir}")


if __name__ == "__main__":
    main()
