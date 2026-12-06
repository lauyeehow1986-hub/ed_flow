"""
tests/test_tier1_tier2_ingesters.py
----------------------------------
TDD tests for Tier 1 (Pooled Multi-Year NHAMCS, Isfahan 143k) and Tier 2
(Stanford MC-MED) leak-free ETL scripts.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, path: Path) -> ModuleType:
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_pooled_nhamcs_temporal_split_and_multislot_rfv() -> None:
    nhamcs = _load_module("ingest_nhamcs_ed", REPO_ROOT / "scripts" / "ingest_nhamcs_ed.py")
    rfv_labels = {10500: "Chest pain", 14150: "Shortness of breath", -9: "Blank"}
    rows = []
    for yr in (2019, 2020, 2021, 2022):
        for i in range(10):
            rows.append(
                {
                    "_source_year": yr,
                    "VMONTH": (i % 12) + 1,
                    "VDAYR": (i % 7) + 1,
                    "ARRTIME": "1430",
                    "WAITTIME": 18,
                    "LOV": 180 + i * 25,
                    "SEX": 1 if i % 2 == 0 else 2,
                    "ARREMS": 1 if i % 3 == 0 else 2,
                    "TEMPF": 986,
                    "PULSE": 84,
                    "RESPR": 18,
                    "BPSYS": 124,
                    "BPDIAS": 78,
                    "POPCT": 98,
                    "IMMEDR": 3,
                    "PAINSCALE": 5,
                    "RFV1": 10500,
                    "RFV2": 14150 if i % 2 == 0 else -9,
                    "RFV3": -9,
                    "GPMED1": 1,
                    "ADMITHOS": 1 if i % 4 == 0 else 0,
                    "CSTRATM": 100 + yr,
                    "CPSUM": 200 + i,
                    "DIAG1": "I209",
                }
            )
    feat_df, audit = nhamcs.transform_nhamcs_dataframe(
        pd.DataFrame(rows), rfv_labels=rfv_labels, split_mode="temporal", seed=42
    )
    assert audit["split_mode"] == "temporal"
    assert audit["years"] == [2019, 2020, 2021, 2022]
    assert (feat_df["split"] == "train").sum() == 20
    assert (feat_df["split"] == "val").sum() == 10
    assert (feat_df["split"] == "test").sum() == 10
    assert "Chest pain | Shortness of breath" in set(feat_df["chiefcomplaint"])
    assert "DIAG1" not in feat_df.columns


def test_isfahan_ingest_patient_disjoint_and_leak_free() -> None:
    isf = _load_module("ingest_isfahan_ed", REPO_ROOT / "scripts" / "ingest_isfahan_ed.py")
    triage_rows = []
    adm_rows = []
    years = [2019, 2020, 2021, 2022]
    for i in range(40):
        yr = years[i // 10]
        # Inject PatientCode=999 in both 2020 (train) and 2022 (test) to verify overlap purge
        pcode = 999 if i in (10, 35) else (5000 + i)
        tcode = 10_000 + i
        triage_rows.append(
            {
                "triage_code": tcode,
                "gender": "Female" if i % 2 == 0 else "Male",
                "age": 40 + i,
                "admission_year": yr,
                "admission_month": 5,
                "admission_day": 10,
                "admission_weekday": 3,
                "admission_hour": 14,
                "kindref": 3 if i % 4 == 0 else 0,
                "ChiefComplaint": "R07.9",
                "CriticalStatus": 1 if i % 5 == 0 else 0,
                "NeedFastExecute": 0,
                "StuporStatus": 0,
                "PainGrade": 4,
                "BlooddpressurSystol": 130.0,
                "BlooddpressurDiastol": 80.0,
                "PulseRate": 88.0,
                "RespiratoryRate": 18.0,
                "Temperature": 37.0,
                "O2Saturation": 98.0,
                "AVPU": "A",
                "TriageGrade": 2,
            }
        )
        adm_rows.append(
            {
                "triage_code": tcode,
                "PatientCode": pcode,
                "DischargeFromED": 0 if i % 2 == 0 else 1,
                "ResidentDate_year": yr,
                "ResidentDate_month": 5,
                "ResidentDate_day": 10,
                "ResidentDate_weekday": 3,
                "ResidentDate_hour": 14,
                "DischargeDate_hour": 0,
                "ResidentDay": 2 if i % 2 == 0 else 0,
                "service_count_lab": 9,
                "service_count_graphy": 3,
                "StatusOnDischarge": 2,
            }
        )
    feat_df, audit = isf.transform_isfahan_tables(pd.DataFrame(triage_rows), pd.DataFrame(adm_rows), split_mode="temporal")
    assert audit["n_dropped_repeat_patient_temporal_overlap"] == 1
    assert "service_count_lab" not in feat_df.columns
    assert "StatusOnDischarge" not in feat_df.columns
    tr_sub = set(feat_df.loc[feat_df["split"] == "train", "subject_id"])
    va_sub = set(feat_df.loc[feat_df["split"] == "val", "subject_id"])
    te_sub = set(feat_df.loc[feat_df["split"] == "test", "subject_id"])
    assert not (tr_sub & va_sub) and not (tr_sub & te_sub) and not (va_sub & te_sub)
    assert 98.0 <= float(feat_df["temperature_f"].median()) <= 99.0


def test_mc_med_ingest_mrn_disjoint_and_landmark_quarantine() -> None:
    mcmed = _load_module("ingest_mc_med", REPO_ROOT / "scripts" / "ingest_mc_med.py")
    visits = []
    orders = []
    for i in range(30):
        mrn = f"MRN_{i // 2}"  # 2 visits per patient
        csn = 9000 + i
        visits.append(
            {
                "MRN": mrn,
                "CSN": csn,
                "Gender": "Female" if i % 2 == 0 else "Male",
                "Means_of_arrival": "Ambulance" if i % 3 == 0 else "Walk-in",
                "Triage_acuity": (i % 5) + 1,
                "Triage_Temp": 36.8,
                "Triage_HR": 82.0,
                "Triage_RR": 16.0,
                "Triage_SpO2": 99.0,
                "Triage_SBP": 122.0,
                "Triage_DBP": 76.0,
                "Pain": 3,
                "CC": "Chest pain",
                "LOS": 3.5 if i % 2 == 0 else 6.0,  # hours -> auto-converted to minutes
                "ED_dispo": "Admit" if i % 3 == 0 else ("LWBS" if i == 11 else "Discharge Home"),
                "Arrival_time": f"2022-03-{(i % 20) + 1:02d} 10:15:00",
            }
        )
        orders.append({"CSN": csn, "order_offset_min": 20.0, "Order_type": "Troponin"})
        orders.append({"CSN": csn, "order_offset_min": 180.0, "Order_type": "BedRequest_Leakage"})

    feat_t0, audit_t0 = mcmed.transform_mcmed_tables(
        pd.DataFrame(visits), orders_df=pd.DataFrame(orders), landmark_minutes=0.0, seed=42
    )
    assert audit_t0["n_orders_kept_pre_landmark"] == 0
    assert audit_t0["n_orders_quarantined_post_landmark"] == 60
    assert not any("BedRequest_Leakage" in txt for txt in feat_t0["chiefcomplaint"])

    tr_sub = set(feat_t0.loc[feat_t0["split"] == "train", "subject_id"])
    va_sub = set(feat_t0.loc[feat_t0["split"] == "val", "subject_id"])
    te_sub = set(feat_t0.loc[feat_t0["split"] == "test", "subject_id"])
    assert not (tr_sub & va_sub) and not (tr_sub & te_sub) and not (va_sub & te_sub)
    assert {"HOME", "ADMITTED", "RENEGED"}.issubset(set(feat_t0["competing_risk_dispo"].unique()))

    feat_t60, audit_t60 = mcmed.transform_mcmed_tables(
        pd.DataFrame(visits), orders_df=pd.DataFrame(orders), landmark_minutes=60.0, seed=42
    )
    assert audit_t60["n_orders_kept_pre_landmark"] == 30
    assert any("Troponin" in txt for txt in feat_t60["chiefcomplaint"])
    assert not any("BedRequest_Leakage" in txt for txt in feat_t60["chiefcomplaint"])
