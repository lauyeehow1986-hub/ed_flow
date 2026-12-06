"""
ingest_isfahan_ed.py
--------------------
Leak-free, strictly PatientCode-disjoint ETL for the Isfahan Teaching Hospital
Open-Access Emergency Department Dataset (`143,582` triage / `143,516` merged stays,
2017-2022; Mendeley Data DOI: `10.17632/vhzyyktrz5.1`, Data in Brief 2024).

Data-audit invariants:
1. `DischargeDate_hour` equals `0` for all rows in this public release, so
   exact sub-day ED LOS hours cannot be derived. Calendar days (`ResidentDay`)
   and `DischargeFromED` (`0 = Inpatient Admission`, `1 = Direct ED Discharge`)
   are exact. Therefore:
   - `los_minutes` encodes calendar-day stay (`ResidentDay >= 1 -> ResidentDay*1440`,
     same-day `ResidentDay == 0 -> 120.0`), making `exceeds_4hr` represent
     multi-day (`>= 1 day`) hospital stay.
   - `admitted_from_ed` (`1` if `DischargeFromED == 0` else `0`) is preserved
     solely as a forbidden post-triage target column for `eval_isfahan_143k.py`.
2. Strictly quarantines all post-admission/service totals (`service_count_lab`,
   `service_count_graphy`, `service_count_action`, `service_count_instrument`,
   `StatusOnDischarge`, `DischargeFromED`, `ResidentDay`, `DischargeDate_*`).
3. Enforces zero `PatientCode` overlap across `train`, `val`, and `test`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


FORBIDDEN_ISFAHAN_POST_TRIAGE_COLS = {
    "service_count_action",
    "service_count_instrument",
    "service_count_lab",
    "service_count_graphy",
    "StatusOnDischarge",
    "DischargeFromED",
    "ResidentDay",
    "DischargeDate_year",
    "DischargeDate_month",
    "DischargeDate_day",
    "DischargeDate_weekday",
    "DischargeDate_hour",
    "admitted_from_ed",
}


def transform_isfahan_tables(
    triage_df: pd.DataFrame,
    admission_df: pd.DataFrame,
    split_mode: str = "temporal",
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Merge ED_triage and ED_admission cleanly with zero post-triage leakage."""
    t = triage_df.copy()
    a = admission_df.copy()
    # Suffix duplicate columns from admission (`gender`, `age`, `KindRef`) to keep triage-time values primary
    merged = t.merge(a, on="triage_code", how="inner", suffixes=("", "_adm"))
    merged = merged.dropna(subset=["triage_code", "PatientCode"]).reset_index(drop=True)

    stay_ids = pd.to_numeric(merged["triage_code"], errors="coerce").astype(np.int64).to_numpy()
    subject_ids = pd.to_numeric(merged["PatientCode"], errors="coerce").astype(np.int64).to_numpy()

    # Triage vitals (exact schema spellings in Isfahan ED_triage.csv)
    temp_raw = pd.to_numeric(merged.get("Temperature"), errors="coerce")
    temp_f = np.where(temp_raw.notna() & (temp_raw > 20.0) & (temp_raw < 45.0), temp_raw * 9.0 / 5.0 + 32.0, temp_raw)
    temp_f = pd.Series(temp_f, index=merged.index).where(lambda s: (s >= 80.0) & (s <= 112.0), np.nan)

    hr = pd.to_numeric(merged.get("PulseRate"), errors="coerce").where(lambda s: (s > 15) & (s < 300), np.nan)
    rr = pd.to_numeric(merged.get("RespiratoryRate"), errors="coerce").where(lambda s: (s > 2) & (s < 100), np.nan)
    o2 = pd.to_numeric(merged.get("O2Saturation"), errors="coerce").where(lambda s: (s > 20) & (s <= 100), np.nan)
    sbp = pd.to_numeric(merged.get("BlooddpressurSystol"), errors="coerce").where(lambda s: (s > 30) & (s < 320), np.nan)
    dbp = pd.to_numeric(merged.get("BlooddpressurDiastol"), errors="coerce").where(lambda s: (s > 15) & (s < 220), np.nan)
    pain = pd.to_numeric(merged.get("PainGrade"), errors="coerce").where(lambda s: (s >= 0) & (s <= 10), np.nan)
    acuity = pd.to_numeric(merged.get("TriageGrade"), errors="coerce").where(lambda s: s.isin([1, 2, 3, 4, 5]), np.nan)
    age = pd.to_numeric(merged.get("age"), errors="coerce").where(lambda s: (s >= 0) & (s <= 120), np.nan)

    has_missing = (
        acuity.isna() | temp_f.isna() | hr.isna() | rr.isna() | o2.isna() | sbp.isna() | dbp.isna()
    ).astype(int).to_numpy()

    # Triage presentation text strictly from ED_triage arrival columns
    cc_base = merged.get("ChiefComplaint", pd.Series("", index=merged.index)).fillna("").astype(str).str.strip()
    avpu = merged.get("AVPU", pd.Series("", index=merged.index)).fillna("").astype(str).str.strip()
    crit = pd.to_numeric(merged.get("CriticalStatus"), errors="coerce").fillna(0).astype(int)
    fast_ex = pd.to_numeric(merged.get("NeedFastExecute"), errors="coerce").fillna(0).astype(int)
    stupor = pd.to_numeric(merged.get("StuporStatus"), errors="coerce").fillna(0).astype(int)
    kindref = pd.to_numeric(merged.get("kindref"), errors="coerce").fillna(-1).astype(int)

    cc_full = [
        " ".join(
            part for part in (
                f"CC_{cc}" if cc else "",
                f"AVPU_{av}" if av else "",
                "CRITICAL" if cr == 1 else "",
                "FAST_EXEC" if fe == 1 else "",
                "STUPOR" if st == 1 else "",
                f"REF_{kr}" if kr >= 0 else "",
            )
            if part
        )
        for cc, av, cr, fe, st, kr in zip(cc_base, avpu, crit, fast_ex, stupor, kindref)
    ]

    gender_raw = merged.get("gender", pd.Series("UNKNOWN", index=merged.index)).fillna("UNKNOWN").astype(str).str.upper()
    gender = np.where(gender_raw.str.startswith("F"), "F", np.where(gender_raw.str.startswith("M"), "M", "UNKNOWN"))

    # Maps ambulance referral code 3 -> AMBULANCE, 0/1/2/5/6 -> WALK IN / REFERRAL, 4 -> UNKNOWN
    transport = np.where(kindref == 3, "AMBULANCE", np.where(kindref == 4, "UNKNOWN", "WALK IN"))

    arr_year = pd.to_numeric(merged.get("ResidentDate_year", merged.get("admission_year")), errors="coerce").fillna(2020).astype(int)
    arr_month = pd.to_numeric(merged.get("ResidentDate_month", merged.get("admission_month")), errors="coerce").fillna(1).clip(1, 12).astype(int)
    arr_day = pd.to_numeric(merged.get("ResidentDate_day", merged.get("admission_day")), errors="coerce").fillna(1).clip(1, 28).astype(int)
    arr_hour = pd.to_numeric(merged.get("ResidentDate_hour", merged.get("admission_hour")), errors="coerce").fillna(12).clip(0, 23).astype(int)
    arr_dow = pd.to_numeric(merged.get("ResidentDate_weekday", merged.get("admission_weekday")), errors="coerce").fillna(1).clip(1, 7).astype(int) - 1

    intimes = pd.to_datetime(
        {
            "year": arr_year,
            "month": arr_month,
            "day": arr_day,
            "hour": arr_hour,
        },
        errors="coerce",
    ).fillna(pd.Timestamp("2020-01-01 12:00:00"))

    # Outcomes (strictly target-only, never arrival predictors)
    res_day = pd.to_numeric(merged["ResidentDay"], errors="coerce").fillna(0).clip(lower=0).astype(int)
    los_min = np.where(res_day > 0, res_day.astype(float) * 1440.0, 120.0)
    outtimes = intimes + pd.to_timedelta(los_min, unit="m")

    disch_ed = pd.to_numeric(merged["DischargeFromED"], errors="coerce").fillna(1).astype(int)
    admitted_flag = (disch_ed == 0).astype(int)
    dispo = np.where(admitted_flag == 1, "ADMITTED", "HOME")
    comp_dispo = np.where(admitted_flag == 1, "ADMITTED", "HOME")

    # Enforce PatientCode-disjoint splits
    if split_mode == "temporal":
        raw_splits = np.where(arr_year >= 2022, "test", np.where(arr_year == 2021, "val", "train"))
        # Purge any PatientCode appearing in multiple years from later splits to ensure 0 patient leakage
        tr_subs = set(subject_ids[raw_splits == "train"])
        va_subs = set(subject_ids[raw_splits == "val"]) - tr_subs
        te_subs = set(subject_ids[raw_splits == "test"]) - tr_subs - va_subs
        keep_mask = (
            (raw_splits == "train")
            | ((raw_splits == "val") & pd.Series(subject_ids).isin(va_subs).to_numpy())
            | ((raw_splits == "test") & pd.Series(subject_ids).isin(te_subs).to_numpy())
        )
        n_dropped_overlap = int((~keep_mask).sum())
    else:
        uniq_subs = pd.Series(subject_ids).drop_duplicates().sample(frac=1.0, random_state=seed).to_numpy()
        n_s = len(uniq_subs)
        n_tr = max(1, int(round(n_s * 0.70)))
        n_va = max(1, int(round(n_s * 0.15)))
        sub_map = {
            s: ("train" if i < n_tr else ("val" if i < n_tr + n_va else "test"))
            for i, s in enumerate(uniq_subs)
        }
        raw_splits = pd.Series(subject_ids).map(sub_map).to_numpy()
        keep_mask = np.ones(len(merged), dtype=bool)
        n_dropped_overlap = 0

    out_df = pd.DataFrame(
        {
            "subject_id": subject_ids[keep_mask],
            "stay_id": stay_ids[keep_mask],
            "hadm_id": np.where(admitted_flag[keep_mask] == 1, stay_ids[keep_mask] + 3_000_000_000, np.nan),
            "intime": intimes.to_numpy()[keep_mask],
            "outtime": outtimes.to_numpy()[keep_mask],
            "los_minutes": los_min[keep_mask],
            "arrival_year": arr_year.to_numpy(dtype=int)[keep_mask],
            "arrival_hour": arr_hour.to_numpy(dtype=int)[keep_mask],
            "arrival_dow": arr_dow.to_numpy(dtype=int)[keep_mask],
            "arrival_month": arr_month.to_numpy(dtype=int)[keep_mask],
            "age_years": age.to_numpy(dtype=float)[keep_mask],
            "gender": gender[keep_mask],
            "arrival_transport": transport[keep_mask],
            "disposition": dispo[keep_mask],
            "competing_risk_dispo": comp_dispo[keep_mask],
            "exceeds_4hr": (res_day.to_numpy()[keep_mask] >= 1).astype(int),
            "admitted_from_ed": admitted_flag[keep_mask],
            "requires_ed_med": np.zeros(int(keep_mask.sum()), dtype=int),
            "time_to_first_med_min": np.full(int(keep_mask.sum()), np.nan, dtype=float),
            "temperature_f": temp_f.to_numpy(dtype=float)[keep_mask],
            "heartrate": hr.to_numpy(dtype=float)[keep_mask],
            "resprate": rr.to_numpy(dtype=float)[keep_mask],
            "o2sat": o2.to_numpy(dtype=float)[keep_mask],
            "sbp": sbp.to_numpy(dtype=float)[keep_mask],
            "dbp": dbp.to_numpy(dtype=float)[keep_mask],
            "pain_numeric": pain.to_numpy(dtype=float)[keep_mask],
            "acuity": acuity.to_numpy(dtype=float)[keep_mask],
            "has_missing_vitals": has_missing[keep_mask],
            "critical_status": crit.to_numpy(dtype=int)[keep_mask],
            "need_fast_execute": fast_ex.to_numpy(dtype=int)[keep_mask],
            "stupor_status": stupor.to_numpy(dtype=int)[keep_mask],
            "chiefcomplaint": np.array(cc_full, dtype=object)[keep_mask],
            "split": raw_splits[keep_mask],
        }
    )

    tr_only = out_df[out_df["split"] == "train"]
    diurnal = (
        tr_only.groupby(["arrival_dow", "arrival_hour"], as_index=False)
        .agg(diurnal_volume=("stay_id", "count"), diurnal_median_los=("los_minutes", "median"))
    )
    out_df = out_df.merge(diurnal, on=["arrival_dow", "arrival_hour"], how="left")
    out_df["diurnal_volume"] = out_df["diurnal_volume"].fillna(float(diurnal["diurnal_volume"].median())).astype(float)
    out_df["diurnal_median_los"] = out_df["diurnal_median_los"].fillna(float(tr_only["los_minutes"].median())).astype(float)

    audit = {
        "status": "ok",
        "dataset": "Isfahan_Teaching_Hospital_ED_2017_2022",
        "split_mode": split_mode,
        "los_granularity": "calendar_days_only_ResidentDay_DischargeDate_hour_all_zero",
        "n_merged_rows": int(len(merged)),
        "n_retained_rows": int(len(out_df)),
        "n_dropped_repeat_patient_temporal_overlap": int(n_dropped_overlap),
        "n_unique_patients": int(out_df["subject_id"].nunique()),
        "split_counts": out_df["split"].value_counts().to_dict(),
        "admitted_from_ed_rate": float(out_df["admitted_from_ed"].mean()),
        "multi_day_stay_rate": float(out_df["exceeds_4hr"].mean()),
        "quarantined_post_triage_cols": sorted(FORBIDDEN_ISFAHAN_POST_TRIAGE_COLS),
    }
    return out_df, audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest Isfahan 143k ED CSVs into leak-free benchmark Parquet")
    parser.add_argument("--data-dir", type=str, default="data/open_isfahan_ed")
    parser.add_argument("--output-dir", type=str, default="data/processed/isfahan_143k_ed")
    parser.add_argument("--split-mode", type=str, default="temporal", choices=["temporal", "patient_random"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    in_dir = Path(args.data_dir)
    t_df = pd.read_csv(in_dir / "ED_triage.csv", low_memory=False)
    a_df = pd.read_csv(in_dir / "ED_admission.csv", low_memory=False)
    feat_df, audit = transform_isfahan_tables(t_df, a_df, split_mode=args.split_mode, seed=args.seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pq_path = out_dir / "isfahan_143k_benchmark_features.parquet"
    feat_df.to_parquet(pq_path, index=False)
    audit["output_parquet"] = str(pq_path)
    (out_dir / "isfahan_ingestion_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
