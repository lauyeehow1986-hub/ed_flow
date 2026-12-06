"""
download_tier2_physionet.py
---------------------------
Sanctioned pure-Python HTTPS streaming downloader & pipeline launcher for Tier 2
PhysioNet credentialed ED cohorts (`MIMIC-IV-ED v2.2` [425,087 stays] and
`Stanford MC-MED v1.0.1` [118,385 visits]).

Zero external `wget.exe` dependency (runs natively on Windows, macOS, and Linux).
Fetches only the required tabular CSV/CSV.GZ files so multi-hundred-GB waveform
directories are not downloaded unnecessarily.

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
from typing import Iterable

import httpx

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
        "remote_prefixes": ("ed/", ""),
    },
    "mc-med": {
        "base_url": "https://physionet.org/files/mc-med/1.0.1/",
        "project_url": "https://physionet.org/content/mc-med/1.0.1/",
        "required_files": [
            "visits.csv",
            "orders.csv",
        ],
        "remote_prefixes": ("data/", ""),
    },
}


def _find_local_file(local_dir: Path, fname: str) -> Path | None:
    alt = fname[:-3] if fname.endswith(".gz") else f"{fname}.gz"
    candidates = [
        local_dir / fname,
        local_dir / alt,
        local_dir / "ed" / fname,
        local_dir / "ed" / alt,
        local_dir / "data" / fname,
        local_dir / "data" / alt,
    ]
    for path in candidates:
        if path.exists() and path.stat().st_size > 0:
            return path
    return None


def resolve_dataset_dir(dataset: str, local_dir: Path) -> Path:
    """Return directory directly containing the required CSV/CSV.GZ files."""
    req = PHYSIONET_ENDPOINTS[dataset]["required_files"]
    first = _find_local_file(local_dir, req[0])
    if first is not None:
        return first.parent
    return local_dir


def verify_local_dataset(dataset: str, local_dir: Path) -> list[str]:
    spec = PHYSIONET_ENDPOINTS[dataset]
    missing: list[str] = []
    for fname in spec["required_files"]:
        if _find_local_file(local_dir, fname) is None:
            missing.append(fname)
    return missing


def _candidate_urls(base_url: str, prefixes: Iterable[str], fname: str) -> list[str]:
    base = base_url.rstrip("/") + "/"
    names = [fname]
    if not fname.endswith(".gz"):
        names.append(f"{fname}.gz")
    urls: list[str] = []
    for pref in prefixes:
        for nm in names:
            rel = f"{pref}{nm}"
            url = f"{base}{rel}"
            if url not in urls:
                urls.append(url)
    return urls


def download_physionet_files(
    dataset: str,
    target_dir: Path,
    username: str,
    password: str,
    client: httpx.Client | None = None,
) -> list[Path]:
    """Download required tabular PhysioNet files cleanly via httpx streaming."""
    spec = PHYSIONET_ENDPOINTS[dataset]
    target_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    owns_client = client is None
    http = client or httpx.Client(
        auth=(username, password),
        follow_redirects=True,
        timeout=httpx.Timeout(connect=30.0, read=180.0, write=30.0, pool=30.0),
    )
    try:
        for fname in spec["required_files"]:
            existing = _find_local_file(target_dir, fname)
            if existing is not None:
                print(f"[PhysioNet:{dataset}] Skipping existing {existing.name} ({existing.stat().st_size:,} bytes)")
                saved_paths.append(existing)
                continue

            downloaded = False
            last_status: int | None = None
            for url in _candidate_urls(spec["base_url"], spec["remote_prefixes"], fname):
                save_name = Path(url).name
                dest_path = target_dir / save_name
                part_path = target_dir / f"{save_name}.part"
                with http.stream("GET", url) as resp:
                    last_status = resp.status_code
                    if resp.status_code == 404:
                        continue
                    if resp.status_code == 401:
                        raise PermissionError(
                            f"PhysioNet authentication failed (HTTP 401) for {dataset}. Check your PhysioNet username and password."
                        )
                    if resp.status_code == 403:
                        raise PermissionError(
                            f"PhysioNet access denied (HTTP 403) for {dataset}. Confirm your PhysioNet CITI training is approved and you signed the dataset DUA at {spec['project_url']}."
                        )
                    resp.raise_for_status()
                    total = 0
                    with part_path.open("wb") as fh:
                        for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                            if chunk:
                                fh.write(chunk)
                                total += len(chunk)
                part_path.replace(dest_path)
                print(f"[PhysioNet:{dataset}] Downloaded {dest_path.name} ({total / (1024 * 1024):.2f} MB)")
                saved_paths.append(dest_path)
                downloaded = True
                break

            if not downloaded:
                raise FileNotFoundError(
                    f"Could not locate {fname} under {spec['base_url']} (last HTTP status: {last_status})."
                )
    finally:
        if owns_client:
            http.close()

    return saved_paths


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

    user = args.username.strip()
    pw = os.environ.get("PHYSIONET_PASS", "")
    if not args.skip_download:
        if not user:
            user = input("PhysioNet username: ").strip()
        if not pw and user:
            pw = getpass.getpass("PhysioNet password: ")
        if not user or not pw:
            print(
                json.dumps(
                    {
                        "status": "blocked_credentials_required",
                        "datasets": targets,
                        "instructions": "Set PHYSIONET_USER and PHYSIONET_PASS after completing CITI training + PhysioNet DUA, or pass --skip-download --local-dir <PATH>.",
                    },
                    indent=2,
                )
            )
            sys.exit(2)

    for ds in targets:
        ds_dir = Path(args.local_dir) if args.local_dir else Path("data") / f"tier2_{ds.replace('-', '_')}"
        if not args.skip_download:
            download_physionet_files(ds, ds_dir, user, pw)

        missing = verify_local_dataset(ds, ds_dir)
        if missing:
            print(
                json.dumps(
                    {
                        "status": "missing_required_files",
                        "dataset": ds,
                        "missing_files": missing,
                        "project_url": PHYSIONET_ENDPOINTS[ds]["project_url"],
                    },
                    indent=2,
                )
            )
            sys.exit(1)

        resolved_dir = resolve_dataset_dir(ds, ds_dir)
        if ds == "mimic-iv-ed":
            pq_out = Path("data/processed/mimic_iv_ed_v22_full/mimic_ed_benchmark_features.parquet")
            pq_out.parent.mkdir(parents=True, exist_ok=True)
            print("[Tier 2] Running leakage gate & MEDS/feature ETL for MIMIC-IV-ED...")
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    (
                        "import sys; sys.path.insert(0, 'scripts'); "
                        "from ed_flow_bench_mcp import audit_mimic_ed_leakage_and_schema, "
                        "build_meds_timeline_and_splits; "
                        f"print(audit_mimic_ed_leakage_and_schema({str(resolved_dir)!r})); "
                        f"print(build_meds_timeline_and_splits({str(resolved_dir)!r}, {str(pq_out.parent)!r}, seed={args.seed}))"
                    ),
                ],
                check=True,
            )
            features_parquet = str(pq_out.parent / "mimic_ed_benchmark_features.parquet")
            out_run = "artifacts/mimic_iv_ed_full_run"
        else:
            print(f"[Tier 2] Running MC-MED ETL (landmark={args.landmark_minutes}m)...")
            subprocess.run(
                [
                    sys.executable,
                    "scripts/ingest_mc_med.py",
                    "--data-dir",
                    str(resolved_dir),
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
