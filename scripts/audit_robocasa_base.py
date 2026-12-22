from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from caf_vla.robocasa_adapter import audit_task, tasks_for_mode


def summarize(rows):
    return {
        "episodes": len(rows),
        "motion": {
            mode: {
                key: max((row[mode][key] for row in rows if row[mode][key] is not None), default=None)
                for key in ("max_xy_m", "max_yaw_rad", "max_torso_delta")
            }
            for mode in ("12d", "7d")
        },
        "full_success": sum(row["12d"]["success"] for row in rows),
        "fixed_success": sum(row["7d"]["success"] for row in rows),
        "lost": sum(row["12d"]["success"] and not row["7d"]["success"] for row in rows),
        "gained": sum(row["7d"]["success"] and not row["12d"]["success"] for row in rows),
    }


def recommended_mode(summary):
    invalid = [task for task, result in summary.items() if result["full_success"] == 0]
    if invalid:
        raise RuntimeError(f"Inconclusive 12D replay: {invalid}")
    return "12d" if any(v["lost"] > v["gained"] for v in summary.values()) else "7d"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", type=Path, required=True)
    parser.add_argument("--out_json", type=Path, required=True)
    parser.add_argument("--rc-mode", choices=("rc24", "rc10"), default="rc24")
    args = parser.parse_args()
    rows = {}
    for task in tasks_for_mode(args.rc_mode):
        rows[task] = audit_task(args.raw_dir, task)
        print(task, summarize(rows[task]), flush=True)
    summary = {task: summarize(records) for task, records in rows.items()}
    total = summarize([row for records in rows.values() for row in records])
    report = {
        "rc_mode": args.rc_mode,
        "tasks": summary,
        "total": total,
        "pairs": rows,
        "recommended_mode": recommended_mode(summary),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out_json.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    os.replace(temporary, args.out_json)


if __name__ == "__main__":
    main()
