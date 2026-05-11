#!/usr/bin/env python3
"""Aggregate corrected offline diagnostics and rollout shortcut-FPR results."""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np


def parse_args():
    p = argparse.ArgumentParser("Aggregate CTS fast-phase diagnostics")
    p.add_argument("--root", required=True, help="Example: runs/cts_v0/maze2d-large-v1")
    p.add_argument("--run_glob", default="seed_*/phase1*")
    p.add_argument("--out_dir", required=True)
    return p.parse_args()


def flatten(d: Dict[str, Any], prefix: str = "") -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in d.items():
        kk = f"{prefix}/{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(flatten(v, kk))
        elif isinstance(v, (list, tuple)):
            # Keep compact scalar list summaries; raw q_dist list is less useful in CSV.
            if all(isinstance(x, (int, float, np.integer, np.floating)) for x in v):
                vals = np.asarray(v, dtype=np.float64)
                out[kk + "_mean"] = float(np.nanmean(vals)) if vals.size else math.nan
                out[kk + "_min"] = float(np.nanmin(vals)) if vals.size else math.nan
                out[kk + "_max"] = float(np.nanmax(vals)) if vals.size else math.nan
                out[kk + "_n"] = int(vals.size)
            else:
                out[kk] = json.dumps(v, ensure_ascii=False)
        else:
            out[kk] = v
    return out


def read_json(path: Path) -> Dict[str, Any]:
    try:
        with path.open("r") as f:
            return json.load(f)
    except Exception:
        return {}


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r.keys()})
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def numeric(x: Any) -> float:
    try:
        v = float(x)
        return v
    except Exception:
        return math.nan


def summarise_by_env_seed(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not rows:
        return []
    keys = sorted({k for r in rows for k in r.keys() if isinstance(r.get(k), (int, float))})
    out: List[Dict[str, Any]] = []
    # one global summary row
    row: Dict[str, Any] = {"group": "all", "n_runs": len(rows)}
    for k in keys:
        vals = np.asarray([numeric(r.get(k)) for r in rows], dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue
        row[k + "/mean"] = float(vals.mean())
        row[k + "/std"] = float(vals.std(ddof=1)) if vals.size > 1 else 0.0
        row[k + "/n"] = int(vals.size)
    out.append(row)
    return out


def main():
    args = parse_args()
    root = Path(args.root)
    run_dirs = [Path(p) for p in glob.glob(str(root / args.run_glob)) if Path(p).is_dir()]
    rows: List[Dict[str, Any]] = []
    diag_rows: List[Dict[str, Any]] = []
    rollout_rows: List[Dict[str, Any]] = []
    record_rows: List[Dict[str, Any]] = []

    for rd in sorted(run_dirs):
        base = {"run_dir": str(rd), "seed_dir": rd.parent.name, "run_name": rd.name}
        meta = read_json(rd / "meta.json")
        if meta:
            base.update({f"meta/{k}": v for k, v in meta.items()})

        # Corrected diagnostics files can have M suffixes.
        for p in sorted(rd.glob("corrected_shortcut_diagnostics*.json")):
            d = flatten(read_json(p))
            row = dict(base)
            row["file"] = p.name
            row.update(d)
            diag_rows.append(row)
            rows.append({**row, "kind": "corrected_diag"})

        # Rollout diagnostic.
        for p in sorted(rd.glob("rollout_shortcut_fpr*.json")):
            j = read_json(p)
            summary = flatten(j.get("summary", j))
            row = dict(base)
            row["file"] = p.name
            row.update(summary)
            rollout_rows.append(row)
            rows.append({**row, "kind": "rollout"})
            for idx, rec in enumerate(j.get("records", [])):
                rr = dict(base)
                rr["file"] = p.name
                rr["record_idx"] = idx
                rr.update(flatten(rec))
                record_rows.append(rr)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "corrected_diagnostics.csv", diag_rows)
    write_csv(out_dir / "rollout_shortcut_fpr.csv", rollout_rows)
    write_csv(out_dir / "rollout_records.csv", record_rows)
    write_csv(out_dir / "all_fast_phase_rows.csv", rows)
    write_csv(out_dir / "summary_mean_std.csv", summarise_by_env_seed(rows))
    with (out_dir / "MANIFEST.json").open("w") as f:
        json.dump({
            "root": str(root),
            "run_glob": args.run_glob,
            "num_run_dirs": len(run_dirs),
            "num_corrected_diag_rows": len(diag_rows),
            "num_rollout_rows": len(rollout_rows),
            "num_rollout_records": len(record_rows),
        }, f, indent=2)
    print(json.dumps({"out_dir": str(out_dir), "num_run_dirs": len(run_dirs), "diag_rows": len(diag_rows), "rollout_rows": len(rollout_rows)}, indent=2))


if __name__ == "__main__":
    main()
