"""
ingest_nhamcs_ed.py
-------------------
Leak-free, cluster-disjoint ETL for CDC NCHS NHAMCS Emergency Department
Public Use Data (Stata `.dta`) into the canonical `ed-flow-benchmark-orchestrator-v3.2`
benchmark feature Parquet schema.

Enforces all five clinical & methodological safeguards:
1. Quarantines all post-ED diagnosis / billing columns (`DIAG*`, `PRDIAG*`, `HDDIAG*`).
2. Cleans all NHAMCS negative sentinel codes (`-9`, `-8`, `-7`) and special vital codes
   (`PULSE == 998` Doppler, `BPDIAS == 998` Palp/Doppler) to `NaN`, and maps `IMMEDR`
   outside `{1..5}` (`0`, `7`, `-8`, `-9`) to `NaN` with `has_missing_vitals = 1`.
3. Scales NHAMCS implied-tenths `TEMPF` (e.g. `986` -> `98.6 F`) and Celsius suspects
   (`< 45`) to Fahrenheit.
4. Maps all competing-risk ED outcomes into `HOME`, `ADMITTED`, `RENEGED` (`LWBS`/`LEFTAMA`),
   and `TRANSFER_EXPIRED` (`TRAN*`/`DOA`/`DIEDED`).
5. Splits `train`/`val`/`test` disjointly on PSU/hospital cluster `(CSTRATM, CPSUM)` with
   train-only `diurnal_volume` and `diurnal_median_los` (zero leakage).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _clean_neg_sentinels(series: pd.Series) -> pd.Series:
    num = pd.to_numeric(series, errors="coerce").astype(float)
    return num.mask(num < 0.0, np.nan)


def _parse_arrival_hour(arrtime_series: pd.Series) -> tuple[np.ndarray, int]:
    hours = np.full(len(arrtime_series), 12, dtype=int)
    n_missing = 0
    for idx, raw in enumerate(arrtime_series):
        s = str(raw).strip() if pd.notna(raw) else ""
        if not s or s.startswith("-"):
            n_missing += 1
            continue
        digits = "".join(ch for ch in s if ch.isdigit())
        if len(digits) >= 3:
            hh = int(digits.zfill(4)[:2])
            if 0 <= hh <= 23:
                hours[idx] = hh
                continue
        n_missing += 1
    return hours, n_missing


def _map_dispositions(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    n = len(df)
    dispo = np.full(n, "HOME", dtype=object)
    comp = np.full(n, "HOME", dtype=object)

    def _flag(col: str) -> np.ndarray:
        if col not in df.columns:
            return np.zeros(n, dtype=bool)
        return pd.to_numeric(df[col], errors="coerce").fillna(0).to_numpy() == 1

    is_died = _flag("DIEDED") | _flag("DOA")
    is_admit = _flag("ADMITHOS") | _flag("OBSHOS")
    is_lwbs = _flag("LWBS")
    is_ama = _flag("LEFTAMA")
    is_reneg = is_lwbs | is_ama | _flag("LEFTB")
    is_xfer = _flag("TRANOTH") | _flag("TRANPSYC") | _flag("TRANNH")
    is_obs_dis = _flag("OBSDIS")

    # Apply priority: transfer/died vs reneged vs admitted vs home
    dispo[is_obs_dis] = "HOME"
    dispo[is_xfer] = "TRANSFER"
    comp[is_xfer] = "TRANSFER_EXPIRED"

    dispo[is_lwbs] = "LEFT WITHOUT BEING SEEN"
    dispo[is_ama] = "LEFT AGAINST MEDICAL ADVICE"
    comp[is_reneg] = "RENEGED"

    dispo[is_admit] = "ADMITTED"
    comp[is_admit] = "ADMITTED"

    dispo[is_died] = "EXPIRED"
    comp[is_died] = "TRANSFER_EXPIRED"
    return dispo, comp


def load_rfv_labels_from_stata(dta_path: Path) -> dict[int, str]:
    with pd.io.stata.StataReader(dta_path) as reader:
        vl = reader.value_labels()
        varlist = list(reader._varlist)
        lbllist = list(reader._lbllist)
    merged: dict[int, str] = {}
    for col in ("RFV3", "RFV2", "RFV1"):
        if col in varlist:
            lbl_name = lbllist[varlist.index(col)]
            if lbl_name in vl:
                merged.update({int(k): str(v) for k, v in vl[lbl_name].items()})
    if merged:
        return merged
    return {int(k): str(v) for k, v in vl.get("RFVF", {}).items()}


def _build_combined_rfv_complaints(work: pd.DataFrame, rfv_map: dict[int, str]) -> pd.Series:
    slot_cols = [c for c in ("RFV1", "RFV2", "RFV3") if c in work.columns]
    if not slot_cols:
        return pd.Series([""] * len(work), index=work.index)
    slot_texts: list[list[str]] = []
    for col in slot_cols:
        rfv_num = pd.to_numeric(work[col], errors="coerce").fillna(-9).astype(int)
        mapped = rfv_num.map(lambda code: "" if code < 0 else rfv_map.get(code, f"RFV_{code}"))
        cleaned = [
            "" if str(txt).strip().lower() in {"", "blank", "nan", "none"} else str(txt).strip()
            for txt in mapped
        ]
        slot_texts.append(cleaned)
    combined = []
    for idx in range(len(work)):
        parts: list[str] = []
        for col_vals in slot_texts:
            val = col_vals[idx]
            if val and val not in parts:
                parts.append(val)
        combined.append(" | ".join(parts))
    return pd.Series(combined, index=work.index)


def transform_nhamcs_dataframe(
    raw_df: pd.DataFrame,
    rfv_labels: dict[int, str] | None = None,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    split_mode: str = "cluster",
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Transform raw NHAMCS ED survey rows into the canonical leak-free benchmark schema."""
    rfv_map = rfv_labels or {}
    n_raw = len(raw_df)

    # Filter strictly to valid positive Length of Visit (LOV > 0)
    lov_clean = _clean_neg_sentinels(raw_df["LOV"])
    valid_mask = lov_clean.notna() & (lov_clean > 0.0)
    work = raw_df.loc[valid_mask].copy().reset_index(drop=True)
    n_dropped = int((~valid_mask).sum())
    los_min = lov_clean.loc[valid_mask].to_numpy(dtype=float)

    # Vitals & sentinel cleanup
    waittime_clean = _clean_neg_sentinels(work["WAITTIME"]) if "WAITTIME" in work.columns else pd.Series(np.nan, index=work.index)
    temp_raw = _clean_neg_sentinels(work["TEMPF"]) if "TEMPF" in work.columns else pd.Series(np.nan, index=work.index)
    valid_temp = temp_raw.dropna()
    if not valid_temp.empty and float(valid_temp.median()) > 200.0:
        temp_f = temp_raw / 10.0
    else:
        temp_f = temp_raw.copy()
    # Convert any stray Celsius readings (< 45) to Fahrenheit
    temp_f = np.where(temp_f.notna() & (temp_f < 45.0), temp_f * 9.0 / 5.0 + 32.0, temp_f)
    temp_f = pd.Series(temp_f, index=work.index).where(lambda s: (s >= 80.0) & (s <= 112.0), np.nan)

    hr = _clean_neg_sentinels(work["PULSE"]) if "PULSE" in work.columns else pd.Series(np.nan, index=work.index)
    n_hr_doppler = int((hr == 998.0).sum())
    hr = hr.mask(hr >= 300.0, np.nan)

    rr = _clean_neg_sentinels(work["RESPR"]) if "RESPR" in work.columns else pd.Series(np.nan, index=work.index)
    rr = rr.mask(rr > 100.0, np.nan)

    o2 = _clean_neg_sentinels(work["POPCT"]) if "POPCT" in work.columns else pd.Series(np.nan, index=work.index)
    o2 = o2.mask((o2 <= 0.0) | (o2 > 100.0), np.nan)

    sbp = _clean_neg_sentinels(work["BPSYS"]) if "BPSYS" in work.columns else pd.Series(np.nan, index=work.index)
    sbp = sbp.mask(sbp >= 350.0, np.nan)

    dbp = _clean_neg_sentinels(work["BPDIAS"]) if "BPDIAS" in work.columns else pd.Series(np.nan, index=work.index)
    n_dbp_palp = int((dbp == 998.0).sum())
    dbp = dbp.mask(dbp >= 250.0, np.nan)

    pain = _clean_neg_sentinels(work["PAINSCALE"]) if "PAINSCALE" in work.columns else pd.Series(np.nan, index=work.index)
    pain = pain.mask(pain > 10.0, np.nan)

    imm_raw = pd.to_numeric(work["IMMEDR"], errors="coerce") if "IMMEDR" in work.columns else pd.Series(np.nan, index=work.index)
    acuity = imm_raw.where(imm_raw.isin([1, 2, 3, 4, 5]), np.nan).astype(float)

    has_missing = (
        acuity.isna() | temp_f.isna() | hr.isna() | rr.isna() | o2.isna() | sbp.isna() | dbp.isna()
    ).astype(int)

    # Arrival time fields
    arr_hour, n_missing_arrtime = _parse_arrival_hour(work["ARRTIME"]) if "ARRTIME" in work.columns else (np.full(len(work), 12), len(work))
    vdayr = pd.to_numeric(work["VDAYR"], errors="coerce").fillna(1).astype(int) if "VDAYR" in work.columns else pd.Series(1, index=work.index)
    arr_dow = np.clip(vdayr.to_numpy() - 1, 0, 6)
    vmonth = pd.to_numeric(work["VMONTH"], errors="coerce").fillna(1).astype(int) if "VMONTH" in work.columns else pd.Series(1, index=work.index)
    arr_month = np.clip(vmonth.to_numpy(), 1, 12)

    # Demographics & transport
    sex_raw = pd.to_numeric(work["SEX"], errors="coerce") if "SEX" in work.columns else pd.Series(np.nan, index=work.index)
    gender = np.where(sex_raw == 1, "F", np.where(sex_raw == 2, "M", "UNKNOWN"))

    ems_raw = pd.to_numeric(work["ARREMS"], errors="coerce") if "ARREMS" in work.columns else pd.Series(np.nan, index=work.index)
    transport = np.where(ems_raw == 1, "AMBULANCE", np.where(ems_raw == 2, "WALK IN", "UNKNOWN"))

    # Chief complaint from RFV1 (+ RFV2/RFV3 when present)
    complaints = _build_combined_rfv_complaints(work, rfv_map)

    # Medications given in ED (`GPMED1..30` in {1, 3}, fallback to `MED == 1` / `NUMMED > 0`)
    gp_cols = [c for c in (f"GPMED{i}" for i in range(1, 31)) if c in work.columns]
    if gp_cols:
        req_med = work[gp_cols].apply(pd.to_numeric, errors="coerce").isin([1, 3]).any(axis=1).astype(int).to_numpy()
    elif "NUMMED" in work.columns:
        req_med = (pd.to_numeric(work["NUMMED"], errors="coerce").fillna(0) > 0).astype(int).to_numpy()
    else:
        req_med = np.zeros(len(work), dtype=int)

    # NHAMCS PUF has WAITTIME (minutes to first provider) rather than Pyxis medication timestamps
    wt_arr = waittime_clean.to_numpy(dtype=float)
    phase1_proxy = np.where(
        (req_med == 1) & np.isfinite(wt_arr) & (wt_arr > 0.0),
        np.minimum(wt_arr, np.maximum(1.0, los_min - 1.0)),
        np.where(req_med == 1, np.clip(los_min * 0.25, 1.0, 120.0), np.nan),
    )

    dispo, comp_dispo = _map_dispositions(work)

    if "_source_year" in work.columns:
        years = pd.to_numeric(work["_source_year"], errors="coerce").fillna(2022).astype(int).to_numpy()
    elif "YEAR" in work.columns:
        years = pd.to_numeric(work["YEAR"], errors="coerce").fillna(2022).astype(int).to_numpy()
    else:
        years = np.full(len(work), 2022, dtype=int)

    # Synthetic calendar-aligned timestamps (used only for schema; Track B always replays SimPy DES)
    intimes = pd.to_datetime(
        [f"{int(yr)}-01-02 00:00:00" for yr in years]
    ) + pd.to_timedelta((arr_month - 1) * 28 + arr_dow, unit="D") + pd.to_timedelta(arr_hour, unit="h")
    outtimes = intimes + pd.to_timedelta(los_min, unit="m")

    n = len(work)
    stay_ids = np.arange(50_000_000, 50_000_000 + n, dtype=np.int64)
    subject_ids = np.arange(80_000_000, 80_000_000 + n, dtype=np.int64)

    # Cluster-disjoint split by (YEAR, CSTRATM, CPSUM) OR temporal split (earlier -> train, max-1 -> val, max -> test)
    if {"CSTRATM", "CPSUM"}.issubset(work.columns):
        clusters = np.array(
            [f"{int(yr)}_{cs}_{cp}" for yr, cs, cp in zip(years, work["CSTRATM"], work["CPSUM"])],
            dtype=object,
        )
    else:
        clusters = stay_ids.astype(str)
    uniq_clusters = pd.Series(clusters).drop_duplicates().sample(frac=1.0, random_state=seed).to_numpy()
    n_c = len(uniq_clusters)

    uniq_years = sorted(set(int(y) for y in years))
    if split_mode == "temporal" and len(uniq_years) >= 3:
        test_yr = uniq_years[-1]
        val_yr = uniq_years[-2]
        splits = np.where(years == test_yr, "test", np.where(years == val_yr, "val", "train"))
    else:
        n_tr_c = max(1, int(round(n_c * train_frac)))
        n_va_c = max(1, int(round(n_c * val_frac)))
        if n_tr_c + n_va_c >= n_c and n_c >= 3:
            n_tr_c = max(1, n_c - 2)
            n_va_c = 1
        cluster_split = {
            c: ("train" if i < n_tr_c else ("val" if i < n_tr_c + n_va_c else "test"))
            for i, c in enumerate(uniq_clusters)
        }
        splits = pd.Series(clusters).map(cluster_split).to_numpy()

    out_df = pd.DataFrame(
        {
            "subject_id": subject_ids,
            "stay_id": stay_ids,
            "hadm_id": np.where(comp_dispo == "ADMITTED", stay_ids + 1_000_000_000, np.nan),
            "intime": intimes,
            "outtime": outtimes,
            "los_minutes": los_min,
            "arrival_hour": arr_hour.astype(int),
            "arrival_dow": arr_dow.astype(int),
            "arrival_month": arr_month.astype(int),
            "gender": gender,
            "arrival_transport": transport,
            "disposition": dispo,
            "competing_risk_dispo": comp_dispo,
            "exceeds_4hr": (los_min > 240.0).astype(int),
            "requires_ed_med": req_med.astype(int),
            "time_to_first_med_min": phase1_proxy,
            "temperature_f": temp_f.to_numpy(dtype=float),
            "heartrate": hr.to_numpy(dtype=float),
            "resprate": rr.to_numpy(dtype=float),
            "o2sat": o2.to_numpy(dtype=float),
            "sbp": sbp.to_numpy(dtype=float),
            "dbp": dbp.to_numpy(dtype=float),
            "pain_numeric": pain.to_numpy(dtype=float),
            "acuity": acuity.to_numpy(dtype=float),
            "has_missing_vitals": has_missing.to_numpy(dtype=int),
            "chiefcomplaint": complaints.to_numpy(),
            "waittime_true_min": wt_arr,
            "split": splits,
        }
    )

    # Train-only diurnal volume and median LOS (strictly zero val/test leakage)
    tr_only = out_df[out_df["split"] == "train"]
    diurnal = (
        tr_only.groupby(["arrival_dow", "arrival_hour"], as_index=False)
        .agg(diurnal_volume=("stay_id", "count"), diurnal_median_los=("los_minutes", "median"))
    )
    out_df = out_df.merge(diurnal, on=["arrival_dow", "arrival_hour"], how="left")
    out_df["diurnal_volume"] = out_df["diurnal_volume"].fillna(float(diurnal["diurnal_volume"].median())).astype(float)
    out_df["diurnal_median_los"] = out_df["diurnal_median_los"].fillna(float(tr_only["los_minutes"].median())).astype(float)

    # Double-check zero quarantined diagnosis columns leaked into output
    forbidden_prefixes = ("DIAG", "PRDIAG", "HDDIAG", "ICD_")
    for col in out_df.columns:
        if col.upper().startswith(forbidden_prefixes) or col.lower() in {"diagnosis", "icd_code", "icd_title"}:
            raise ValueError(f"Quarantined column {col} appeared in output schema!")

    audit = {
        "status": "ok",
        "dataset": f"CDC_NHAMCS_{'_'.join(str(y) for y in uniq_years)}_ED",
        "split_mode": split_mode,
        "years": [int(y) for y in uniq_years],
        "n_raw_rows": int(n_raw),
        "n_retained_rows": int(len(out_df)),
        "n_dropped_invalid_los": int(n_dropped),
        "n_unique_psu_clusters": int(n_c),
        "split_counts": out_df["split"].value_counts().to_dict(),
        "cluster_split_counts": {
            sp: int(pd.Series(clusters[out_df["split"].to_numpy() == sp]).nunique())
            for sp in ("train", "val", "test")
        },
        "competing_risk_breakdown": out_df["competing_risk_dispo"].value_counts().to_dict(),
        "data_quality_hazards_cleaned": {
            "missing_or_zero_los_dropped": int(n_dropped),
            "hr_doppler_998_cleaned": int(n_hr_doppler),
            "dbp_palp_998_cleaned": int(n_dbp_palp),
            "missing_or_non_esi_acuity": int(out_df["acuity"].isna().sum()),
            "has_missing_vitals_rows": int(out_df["has_missing_vitals"].sum()),
            "missing_arrtime_rows": int(n_missing_arrtime),
            "waittime_valid_rows": int(np.isfinite(wt_arr).sum()),
        },
        "methodological_notes": [
            "DIAGNOSIS_LEAKAGE_GUARD: Quarantined all NHAMCS DIAG1..5, PRDIAG1..5, HDDIAG1..5 columns.",
            "CLUSTER_DISJOINT_SPLIT: Split 70/15/15 disjointly across (CSTRATM, CPSUM) PSU clusters.",
            "TEMPF_SCALING: Divided implied-tenths Fahrenheit TEMPF (e.g. 986 -> 98.6 F) and converted Celsius <45.",
            "TIME_TO_FIRST_MED_PROXY: Used valid NHAMCS WAITTIME as Phase-1 provider-contact proxy when GPMED in {1,3}.",
        ],
    }
    return out_df, audit


def _infer_year_from_path(path: Path) -> int:
    m = re.search(r"(20\d{2})", path.name)
    return int(m.group(1)) if m else 2022


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest one or more CDC NHAMCS ED Stata files to benchmark Parquet")
    parser.add_argument("--input-dta", type=str, default="data/open_nhamcs_2022/ed2022-stata.dta")
    parser.add_argument("--input-dtas", type=str, default="", help="Comma-separated .dta paths for pooled multi-year NHAMCS")
    parser.add_argument("--split-mode", type=str, default="cluster", choices=["cluster", "temporal"])
    parser.add_argument("--output-dir", type=str, default="data/processed/nhamcs_2022_ed")
    parser.add_argument("--output-name", type=str, default="nhamcs_2022_benchmark_features.parquet")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dta_paths = (
        [Path(p.strip()) for p in args.input_dtas.split(",") if p.strip()]
        if args.input_dtas.strip()
        else [Path(args.input_dta)]
    )
    frames: list[pd.DataFrame] = []
    rfv_labels: dict[int, str] = {}
    for dp in dta_paths:
        df_yr = pd.read_stata(dp, convert_categoricals=False)
        df_yr["_source_year"] = _infer_year_from_path(dp)
        frames.append(df_yr)
        rfv_labels.update(load_rfv_labels_from_stata(dp))

    raw_df = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
    feat_df, audit = transform_nhamcs_dataframe(
        raw_df, rfv_labels=rfv_labels, split_mode=args.split_mode, seed=args.seed
    )

    pq_name = "nhamcs_pooled_benchmark_features.parquet" if len(dta_paths) > 1 and args.output_name == "nhamcs_2022_benchmark_features.parquet" else args.output_name
    pq_path = out_dir / pq_name
    feat_df.to_parquet(pq_path, index=False)
    audit["output_parquet"] = str(pq_path)
    audit_path = out_dir / ("nhamcs_pooled_ingestion_audit.json" if len(dta_paths) > 1 else "nhamcs_2022_ingestion_audit.json")
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
