"""
tests/test_nhamcs_ingest.py
---------------------------
TDD verification for CDC NHAMCS 2022 ED ETL (`scripts/ingest_nhamcs_ed.py`)
and small-cohort / all-NaN hardening in `scripts/03_models_benchmark.py`.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, path: Path) -> ModuleType:
    if not path.exists():
        pytest.fail(f"Expected module {path} to exist")
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_models_markov_handles_all_nan_med_times_and_small_nlp_vocab() -> None:
    models_mod = _load_module("ed_bench_03_models_tdd", REPO_ROOT / "scripts" / "03_models_benchmark.py")
    rng = np.random.default_rng(7)
    n = 36
    splits = ["train"] * 24 + ["val"] * 6 + ["test"] * 6
    df = pd.DataFrame(
        {
            "subject_id": np.arange(1, n + 1),
            "stay_id": np.arange(100, 100 + n),
            "los_minutes": rng.uniform(45, 420, size=n),
            "exceeds_4hr": ([0, 1] * (n // 2)),
            "requires_ed_med": ([1, 1, 0, 1] * (n // 4)),
            # All NaN time_to_first_med_min triggers the `np.nan or 60.0` bug!
            "time_to_first_med_min": np.full(n, np.nan),
            "acuity": ([1, 2, 3] * (n // 3)),
            "arrival_transport": ["WALK IN"] * n,
            "heartrate": np.full(n, 80.0),
            "sbp": np.full(n, 120.0),
            "o2sat": np.full(n, 98.0),
            "chiefcomplaint": ["pain"] * n,  # minimal vocab for SVD edge case
            "split": splits,
        }
    )
    mk_arts = models_mod.fit_paradigm_3_markov_phasetype(df)
    for art in mk_arts:
        assert not np.isnan(art.prob_exceeds_4hr_test).any(), f"{art.name} returned NaN probs"
        assert not np.isnan(art.pred_los_test).any(), f"{art.name} returned NaN pred_los"

    nlp_art = models_mod.fit_paradigm_8_clinical_nlp(df, seed=7, use_pretrained=False)
    assert len(nlp_art.prob_exceeds_4hr_test) == 6
    assert not np.isnan(nlp_art.prob_exceeds_4hr_test).any()


def _make_synthetic_nhamcs_frame(n_clusters: int = 24, per_cluster: int = 3) -> tuple[pd.DataFrame, dict[int, str]]:
    rng = np.random.default_rng(42)
    rows = []
    rfv_labels = {
        -9: "Blank",
        10100: "Fever",
        10500: "Chest pain and related symptoms",
        15450: "Abdominal pain, cramps, spasms",
        20050: "Headache, pain in head",
    }
    rfv_codes = [10100, 10500, 15450, 20050]
    idx = 0
    for c_idx in range(n_clusters):
        cstrat = 20100000 + (c_idx % 4)
        cpsum = 100000 + c_idx
        for p_idx in range(per_cluster):
            idx += 1
            # Inject edge cases cleanly on specific rows
            lov = -9 if idx == 1 else (0 if idx == 2 else float(rng.integers(40, 600)))
            waittime = -7 if idx == 3 else (-9 if idx == 4 else float(rng.integers(5, 120)))
            tempf = 986 if idx != 5 else -9
            if idx == 6:
                tempf = 37.2  # rare Celsius trap
            pulse = 998 if idx == 7 else (-9 if idx == 8 else 88)
            bpdias = 998 if idx == 9 else (-9 if idx == 10 else 76)
            immedr = 0 if idx == 11 else (7 if idx == 12 else (-8 if idx == 13 else int((idx % 5) + 1)))
            painscale = -9 if idx % 3 == 0 else int(idx % 11)
            arrems = -8 if idx == 14 else (1 if idx % 4 == 0 else 2)
            rfv1 = -9 if idx == 15 else rfv_codes[idx % len(rfv_codes)]

            admit = 1 if idx % 5 == 0 else 0
            lwbs = 1 if idx == 16 else 0
            leftama = 1 if idx == 17 else 0
            tranoth = 1 if idx == 18 else 0
            dieded = 1 if idx == 19 else 0

            rows.append(
                {
                    "VMONTH": (idx % 12) + 1,
                    "VDAYR": (idx % 7) + 1,
                    "ARRTIME": f"{(idx * 3) % 24:02d}15" if idx != 20 else "-9",
                    "WAITTIME": waittime,
                    "LOV": lov,
                    "AGE": int(rng.integers(1, 90)),
                    "SEX": 1 if idx % 2 == 0 else 2,
                    "ARREMS": arrems,
                    "TEMPF": tempf,
                    "PULSE": pulse,
                    "RESPR": -9 if idx == 21 else 18,
                    "BPSYS": -9 if idx == 22 else 128,
                    "BPDIAS": bpdias,
                    "POPCT": -9 if idx == 23 else 98,
                    "IMMEDR": immedr,
                    "PAINSCALE": painscale,
                    "RFV1": rfv1,
                    "MED": 1 if idx % 2 == 0 else 0,
                    "NUMMED": 2 if idx % 2 == 0 else 0,
                    "GPMED1": 1 if idx % 2 == 0 else -7,
                    "GPMED2": -7,
                    "ADMITHOS": admit,
                    "OBSHOS": 0,
                    "LWBS": lwbs,
                    "LEFTAMA": leftama,
                    "TRANOTH": tranoth,
                    "TRANPSYC": 0,
                    "TRANNH": 0,
                    "DOA": 0,
                    "DIEDED": dieded,
                    "CSTRATM": cstrat,
                    "CPSUM": cpsum,
                    "PATCODE": p_idx + 1,
                    "DIAG1": "R079",
                    "DIAG2": "I10",
                    "PRDIAG1": "99284",
                    "HDDIAG1": "J189",
                }
            )
    return pd.DataFrame(rows), rfv_labels


def test_nhamcs_ingest_cleans_sentinels_quarantines_diag_and_splits_by_cluster(tmp_path: Path) -> None:
    ingest_mod = _load_module("ingest_nhamcs_ed", REPO_ROOT / "scripts" / "ingest_nhamcs_ed.py")
    raw_df, rfv_labels = _make_synthetic_nhamcs_frame()
    feat_df, audit = ingest_mod.transform_nhamcs_dataframe(raw_df, rfv_labels=rfv_labels, seed=42)

    # 1. Rows with LOV <= 0 dropped (rows idx=1 (-9) and idx=2 (0))
    assert audit["n_raw_rows"] == len(raw_df)
    assert audit["n_dropped_invalid_los"] == 2
    assert len(feat_df) == len(raw_df) - 2

    # 2. Post-ED diagnosis columns strictly quarantined
    for col in feat_df.columns:
        up = col.upper()
        assert not (up.startswith("DIAG") or up.startswith("PRDIAG") or up.startswith("HDDIAG") or col in {"icd_code", "icd_title"})

    # 3. Negative sentinels and 998 Doppler codes converted to NaN
    assert feat_df["temperature_f"].min(skipna=True) >= 85.0
    assert feat_df["temperature_f"].max(skipna=True) <= 110.0
    assert feat_df["heartrate"].max(skipna=True) < 300.0
    assert feat_df["dbp"].max(skipna=True) < 300.0
    assert (feat_df["pain_numeric"].dropna() >= 0).all()

    # 4. TEMPF tenths scaling + Celsius conversion
    # Normal row should be ~98.6, Celsius 37.2 row should be ~98.96
    assert 98.0 <= float(feat_df["temperature_f"].median()) <= 99.5

    # 5. IMMEDR strictly {1..5} or NaN (0, 7, -8, -9 -> NaN)
    valid_ac = feat_df["acuity"].dropna()
    assert set(valid_ac.unique()).issubset({1.0, 2.0, 3.0, 4.0, 5.0})
    assert feat_df["acuity"].isna().sum() >= 3

    # 6. RFV1 mapped cleanly to text (and -9 -> "")
    assert "Chest pain and related symptoms" in set(feat_df["chiefcomplaint"])
    assert "Blank" not in set(feat_df["chiefcomplaint"])

    # 7. Competing risk dispositions preserve all 4 classes
    assert {"HOME", "ADMITTED", "RENEGED", "TRANSFER_EXPIRED"}.issubset(set(feat_df["competing_risk_dispo"].unique()))

    # 8. Cluster-disjoint & patient-disjoint splits
    tr_sub = set(feat_df.loc[feat_df["split"] == "train", "subject_id"])
    va_sub = set(feat_df.loc[feat_df["split"] == "val", "subject_id"])
    te_sub = set(feat_df.loc[feat_df["split"] == "test", "subject_id"])
    assert not (tr_sub & va_sub) and not (tr_sub & te_sub) and not (va_sub & te_sub)

    assert "psu_cluster" not in feat_df.columns or (
        set(feat_df.loc[feat_df["split"] == "train", "psu_cluster"]).isdisjoint(set(feat_df.loc[feat_df["split"] == "test", "psu_cluster"]))
    )

    # 9. Required canonical schema columns present
    required_cols = {
        "subject_id", "stay_id", "intime", "outtime", "los_minutes",
        "arrival_hour", "arrival_dow", "arrival_month", "gender",
        "arrival_transport", "disposition", "competing_risk_dispo",
        "exceeds_4hr", "requires_ed_med", "time_to_first_med_min",
        "temperature_f", "heartrate", "resprate", "o2sat", "sbp", "dbp",
        "pain_numeric", "acuity", "has_missing_vitals", "chiefcomplaint",
        "diurnal_volume", "diurnal_median_los", "split",
    }
    assert required_cols.issubset(set(feat_df.columns))
