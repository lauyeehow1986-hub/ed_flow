"""
download_tier2_physionet.py
---------------------------
Sanctioned downloader & pipeline launcher for Tier 2 PhysioNet credentialed ED
cohorts (`MIMIC-IV-ED v2.2` [425,087 stays] and `Stanford MC-MED v1.0.1`
[118,385 visits]).

Never bypasses PhysioNet authentication or mirrors restricted clinical data.
Requires your own PhysioNet credentialed account (`PHYSIONET_USER` /
`PHYSIONET_PASS` env vars or `--username` / interactive password) with CITI
Human Subjects training and signed dataset Data Use Agreement (DUA), OR an
already-downloaded local directory passed via `--skip-download --local-dir`.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import subprocess
import sys
from pathlib import Path

PHYSIONET_ENDPOINTS = {
    "mimic-iv-ed": {
        "base_url": "https://physionet.org/files/mimic-iv-ed/2.2/",
        "project_url": "https://physionet.org/content/mimic-iv-ed/2.2/",
        "required_files": [
            "edstays.csv.gz",
            "triage.csv.gz",
            "vitalsign.csv.gz",
            "pyxis.csv.gz",
            "medrecon.csv.gz",
            "diagnosis.csv.gz",
        ],
    },
    "mc-med": {
        "base_url": "https://physionet.org/files/mc-med/1.0.1/",
        "project_url": "https://physionet.org/content/mc-med/1.0.1/",
        "required_files": [
            "visits.csv",
            "orders.csv",
        ],
    },
}


def verify_local_dataset(dataset: str, local_dir: Path) -> list[str]:
    spec = PHYSIONET_ENDPOINTS[dataset]
    missing: list[str] = []
    for fname in spec["required_files"]:
        alt = fname[:-3] if fname.endswith(".gz") else f"{fname}.gz"
        if not ((local_dir / fname).exists() or (local_dir / alt).exists() or (local_dir / "ed" / fname).exists()):
            missing.append(fname)
    return missing


def download_via_wget(dataset: str, target_dir: Path, username: str, password: str) -> None:
    spec = PHYSIONET_ENDPOINTS[dataset]
    target_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "wget",
        "-r",
        "-N",
        "-c",
        "-np",
        "-nH",
        "--cut-dirs=3",
        "--user",
        username,
        "--password",
        password,
        "-P",
        str(target_dir),
        spec["base_url"],
    ]
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download & run Tier 2 PhysioNet ED cohorts cleanly")
    parser.add_argument("--dataset", choices=["mimic-iv-ed", "mc-med", "both"], required=True)
    parser.add_argument("--username", type=str, default=os.environ.get("PHYSIONET_USER", ""))
    parser.add_argument("--skip-download", action="store_true", help="Use already-downloaded files in --local-dir")
    parser.add_argument("--local-dir", type=str, default="", help="Existing local dataset folder when --skip-download is set")
    parser.add_argument("--landmark-minutes", type=float, default=0.0, help="MC-MED order landmark window (min)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    targets = ["mimic-iv-ed", "mc-med"] if args.dataset == "both" else [args.dataset]
    for ds in targets:
        ds_dir = Path(args.local_dir) if args.local_dir else Path("data") / f"tier2_{ds.replace('-', '_')}"
        if not args.skip_download:
            user = args.username.strip() or input("PhysioNet username: ").strip()
            pw = os.environ.get("PHYSIONET_PASS", "") or getpass.getpass(f"PhysioNet password for {user}: ")
            if not user or not pw:
                print(
                    json.dumps(
                        {
                            "status": "blocked_credentials_required",
                            "dataset": ds,
                            "project_url": PHYSIONET_ENDPOINTS[ds]["project_url"],
                            "instructions": "Set PHYSIONET_USER and PHYSIONET_PASS after completing CITI training + PhysioNet DUA, or pass --skip-download --local-dir <PATH>.",
                        },
                        indent=2,
                    )
                )
                sys.exit(2)
            download_via_wget(ds, ds_dir, user, pw)

        missing = verify_local_dataset(ds, ds_dir)
        if missing:
            print(
                json.dumps(
                    {
                        "status": "missing_required_files",
                        "dataset": ds,
                        "local_dir": str(ds_dir),
                        "missing_files": missing,
                        "project_url": PHYSIONET_ENDPOINTS[ds]["project_url"],
                    },
                    indent=2,
                )
            )
            sys.exit(1)

        if ds == "mimic-iv-ed":
            pq_out = Path("data/processed/mimic_iv_ed_v22_full/mimic_ed_benchmark_features.parquet")
            pq_out.parent.mkdir(parents=True, exist_ok=True)
            print(f"[Tier 2] Running leakage gate & MEDS/feature ETL for MIMIC-IV-ED in {ds_dir}...")
            subprocess.run(
                [
                    sys.executable,
                    "scripts/ed_flow_bench_mcp.py",
                ],
                check=False,
            )
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    (
                        "from scripts.ed_flow_bench_mcp import audit_mimic_ed_leakage_and_schema, "
                        "build_meds_timeline_and_splits; "
                        f"print(audit_mimic_ed_leakage_and_schema({str(ds_dir)!r})); "
                        f"print(build_meds_timeline_and_splits({str(ds_dir)!r}, {str(pq_out.parent)!r}, seed={args.seed}))"
                    ),
                ],
                check=True,
            )
            features_parquet = str(pq_out.parent / "mimic_ed_benchmark_features.parquet")
            out_run = "artifacts/mimic_iv_ed_full_run"
        else:
            print(f"[Tier 2] Running MC-MED ETL (landmark={args.landmark_minutes}m) in {ds_dir}...")
            subprocess.run(
                [
                    sys.executable,
                    "scripts/ingest_mc_med.py",
                    "--data-dir",
                    str(ds_dir),
                    "--output-dir",
                    "data/processed/mc_med_full",
                    "--landmark-minutes",
                    str(args.landmark_minutes),
                    "--seed",
                    str(args.seed),
                ],
                check=True,
            )
            features_parquet = "data/processed/mc_med_full/mc_med_benchmark_features.parquet"
            out_run = "artifacts/mc_med_full_run"

        subprocess.run(
            [
                sys.executable,
                "scripts/run_all_benchmarks.py",
                "--features-parquet",
                features_parquet,
                "--output-dir",
                out_run,
                "--decision-mode",
                "mock",
                "--auto-calibrate-beds",
                "--target-rho",
                "0.82",
                "--seed",
                str(args.seed),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
