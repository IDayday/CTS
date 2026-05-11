#!/usr/bin/env python3
"""Aggregate CTS Phase-2B rollout and search-audit JSON files."""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Aggregate CTS Phase-2B outputs")
    p.add_argument("--root", required=True, help="Usually runs/cts_v0/<env>")
    p.add_argument("--run_glob", default="seed_*/phase1_maze2d_large_seed*", help="Glob under --root")
    p.add_argument("--out_dir", required=True)
    return p.parse_args()


def flatten(d: Dict[str, Any], prefix: str = "") -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}/{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(flatten(v, key))
        elif isinstance(v, (list, tuple)):
            out[key] = json.dumps(v)
        else:
            out[key] = v
    return out


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    cols = sorted({k for r in rows for k in r.keys()})
    # Put common columns first.
    preferred = ["env_name", "seed", "file", "kind", "phase", "variant", "M", "candidate_M", "qdist_scale", "num_pairs", "planner_pairs"]
    cols = [c for c in preferred if c in cols] + [c for c in cols if c not in preferred]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for r in rows:
            writer.writerow({c: r.get(c, "") for c in cols})


def load_json(path: Path) -> Any:
    with path.open("r") as f:
        return json.load(f)


def extract_seed(path: Path) -> int | None:
    m = re.search(r"seed[_-](\d+)", str(path))
    return int(m.group(1)) if m else None


def numeric(x: Any) -> float | None:
    try:
        if x is None or x == "":
            return None
        y = float(x)
        return y if math.isfinite(y) else None
    except Exception:
        return None


def summarize_mean_std(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not rows:
        return []
    group_keys = []
    for k in ["kind", "phase", "variant", "M", "qdist_scale", "candidate_M"]:
        if any(k in r for r in rows):
            group_keys.append(k)
    if not group_keys:
        group_keys = ["kind"]
    groups: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
    for r in rows:
        key = tuple(r.get(k, "") for k in group_keys)
        groups.setdefault(key, []).append(r)
    out: List[Dict[str, Any]] = []
    for key, gr in groups.items():
        base = {k: v for k, v in zip(group_keys, key)}
        numeric_cols = sorted({k for r in gr for k, v in r.items() if numeric(v) is not None})
        for col in numeric_cols:
            vals = [numeric(r.get(col)) for r in gr]
            vals = [v for v in vals if v is not None]
            if len(vals) >= 1:
                row = dict(base)
                row.update({"metric": col, "n": len(vals), "mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0})
                out.append(row)
    return out


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    out_dir = Path(args.out_dir)
    run_dirs = sorted(root.glob(args.run_glob))

    rollout_summary_rows: List[Dict[str, Any]] = []
    rollout_record_rows: List[Dict[str, Any]] = []
    search_rows: List[Dict[str, Any]] = []
    search_debug_rows: List[Dict[str, Any]] = []

    for rd in run_dirs:
        if not rd.is_dir():
            continue
        seed = extract_seed(rd)
        for jf in sorted(rd.glob("rollout_shortcut_fpr_v2*.json")):
            data = load_json(jf)
            summ = flatten(data.get("summary", {}))
            summ.update({"file": str(jf), "kind": "rollout_v2", "seed": data.get("summary", {}).get("seed", seed)})
            rollout_summary_rows.append(summ)
            for rec in data.get("records", []):
                row = flatten(rec)
                row.update({"file": str(jf), "kind": "rollout_v2", "seed": rec.get("seed", seed)})
                rollout_record_rows.append(row)
        for jf in sorted(rd.glob("search_correction_audit*.json")):
            data = load_json(jf)
            for sr in data.get("summary_rows", []):
                row = flatten(sr)
                row.update({"file": str(jf), "kind": "search_audit", "seed": sr.get("seed", seed)})
                search_rows.append(row)
            for rec in data.get("debug_records", []):
                row = flatten(rec)
                row.update({"file": str(jf), "kind": "search_audit_debug", "seed": seed})
                search_debug_rows.append(row)

    write_csv(out_dir / "rollout_v2_summary.csv", rollout_summary_rows)
    write_csv(out_dir / "rollout_v2_records.csv", rollout_record_rows)
    write_csv(out_dir / "search_correction_audit.csv", search_rows)
    write_csv(out_dir / "search_correction_debug_records.csv", search_debug_rows)

    all_rows = rollout_summary_rows + search_rows
    write_csv(out_dir / "phase2b_all_summary_rows.csv", all_rows)
    write_csv(out_dir / "phase2b_mean_std.csv", summarize_mean_std(all_rows))

    manifest = {
        "root": str(root),
        "run_glob": args.run_glob,
        "num_run_dirs": len(run_dirs),
        "num_rollout_files": len({r["file"] for r in rollout_summary_rows}),
        "num_search_files": len({r["file"] for r in search_rows}),
        "outputs": [
            "rollout_v2_summary.csv",
            "rollout_v2_records.csv",
            "search_correction_audit.csv",
            "search_correction_debug_records.csv",
            "phase2b_all_summary_rows.csv",
            "phase2b_mean_std.csv",
        ],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
