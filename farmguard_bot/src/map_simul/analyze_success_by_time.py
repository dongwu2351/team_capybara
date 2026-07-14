from __future__ import annotations

"""Build cumulative success-rate tables from a herding results CSV."""

import argparse
import csv
import json
import math
from pathlib import Path


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"No trial rows found in {path}")
    return rows


def _time_table(
    rows: list[dict[str, str]], field: str, bin_width_s: float
) -> list[dict[str, int | float | str]]:
    total = len(rows)
    maximum = max(float(row[field]) for row in rows)
    bin_count = max(1, int(math.ceil(maximum / bin_width_s)))
    table: list[dict[str, int | float | str]] = []
    cumulative = 0

    for index in range(bin_count):
        lower = index * bin_width_s
        upper = (index + 1) * bin_width_s
        # First interval includes zero; later intervals are (lower, upper].
        successes = sum(
            row["success"] == "True"
            and (float(row[field]) >= lower if index == 0 else float(row[field]) > lower)
            and float(row[field]) <= upper
            for row in rows
        )
        cumulative += successes
        table.append(
            {
                "time_basis": field,
                "interval": f"{lower:g}-{upper:g}s",
                "interval_start_exclusive_s": lower if index > 0 else 0.0,
                "interval_end_inclusive_s": upper,
                "successes_in_interval": successes,
                "interval_success_percent_of_all_trials": 100.0 * successes / total,
                "cumulative_successes": cumulative,
                "cumulative_success_rate_percent": 100.0 * cumulative / total,
                "not_successful_by_interval_end": total - cumulative,
            }
        )
    return table


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--bin-width-s", type=float, default=5.0)
    args = parser.parse_args()
    if args.bin_width_s <= 0.0:
        parser.error("--bin-width-s must be positive")

    input_path = args.input.resolve()
    output_dir = (
        args.output_dir.resolve() if args.output_dir is not None else input_path.parent
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = _read_rows(input_path)

    total_time = _time_table(rows, "total_time_s", args.bin_width_s)
    drive_time = _time_table(rows, "drive_time_s", args.bin_width_s)
    success_count = sum(row["success"] == "True" for row in rows)
    timeout_count = sum(row["timeout"] == "True" for row in rows)
    output = {
        "definition": (
            "Each interval rate is successes occurring in that interval divided by all "
            "trials. Cumulative rate is successes completed by the interval end divided "
            "by all trials. Interval lower bounds are exclusive except at zero."
        ),
        "input": str(input_path),
        "trials": len(rows),
        "successes": success_count,
        "overall_success_rate_percent": 100.0 * success_count / len(rows),
        "timeouts": timeout_count,
        "bin_width_s": args.bin_width_s,
        "total_mission_time": total_time,
        "active_drive_time": drive_time,
    }

    _write_csv(output_dir / "success_by_total_time.csv", total_time)
    _write_csv(output_dir / "success_by_drive_time.csv", drive_time)
    (output_dir / "success_by_time.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"trials={len(rows)}, successes={success_count} ({100.0 * success_count / len(rows):.2f}%)")
    print("Total mission time cumulative success rate:")
    for row in total_time:
        print(
            f"  <= {row['interval_end_inclusive_s']:g}s: "
            f"{row['cumulative_successes']}/{len(rows)} "
            f"({row['cumulative_success_rate_percent']:.2f}%)"
        )
    print(f"outputs={output_dir}")


if __name__ == "__main__":
    main()
