from __future__ import annotations

"""Compare the existing rule-based controller on normal and corner spawns.

The existing ``HerdingEnv`` corner implementation is used unchanged, including
its 0.20-0.45 m corner spawn range, balanced forced-corner setup, opening
escape action, collision projection, and immediate siren behaviour.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import math
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np

# The qvit_slam interpreter has the simulation stack but its user-level SB3
# installation cannot see cloudpickle. Reuse the base Conda copy read-only;
# this avoids installing packages or changing the existing environment.
try:
    import cloudpickle as _cloudpickle  # noqa: F401
except ModuleNotFoundError:
    candidates: list[Path] = []
    conda_exe = os.environ.get("CONDA_EXE")
    if conda_exe:
        candidates.append(Path(conda_exe).resolve().parent.parent / "Lib" / "site-packages")
    candidates.extend(
        [
            Path("C:/ProgramData/Anaconda3/Lib/site-packages"),
            Path.home() / "anaconda3" / "Lib" / "site-packages",
        ]
    )
    for candidate in candidates:
        if (candidate / "cloudpickle").is_dir():
            sys.path.append(str(candidate))
            break

from run_500_parallel import HerdingEnv, _expert_transformer_action


_ENV: HerdingEnv | None = None


def _init_worker(pgm_path: str, scenario: str, timeout_s: float) -> None:
    global _ENV
    cv2.setNumThreads(0)
    _ENV = HerdingEnv(pgm_path, scenario=scenario, record_history=False)
    # Instance attributes override the class defaults without editing
    # run_500_parallel.py.  The environment checks success before timeout.
    _ENV.NORMAL_TIMEOUT_S = timeout_s
    _ENV.CORNER_TIMEOUT_S = timeout_s
    # Observations are not consumed by the rule-based expert. Avoid allocating
    # the 28-channel image stack while preserving all physics/control updates.
    _ENV._observation = lambda measured: np.empty(0, dtype=np.uint8)


def _run_episode(task: tuple[int, int, int | None]) -> dict[str, object]:
    trial, episode_seed, corner_id = task
    if _ENV is None:
        raise RuntimeError("Worker environment was not initialized")
    options = {"corner_id": corner_id} if corner_id is not None else None
    _, reset_info = _ENV.reset(seed=episode_seed, options=options)
    terminated = truncated = False
    info: dict[str, object] = {}
    while not (terminated or truncated):
        action = _expert_transformer_action(_ENV)
        _, _, terminated, truncated, info = _ENV.step(action)
    row = dict(info["episode_metrics"])
    row["trial"] = trial
    row["episode_seed"] = episode_seed
    row["drive_time_s"] = row["total_time_s"]
    row["forced_corner_id"] = (
        HerdingEnv.CORNER_NAMES[corner_id] if corner_id is not None else None
    )
    row["reset_spawn_scenario"] = reset_info["spawn_scenario"]
    return row


def _wilson(successes: int, trials: int) -> list[float]:
    z = 1.959963984540054
    p = successes / trials
    denominator = 1.0 + z * z / trials
    center = (p + z * z / (2.0 * trials)) / denominator
    margin = z * math.sqrt(p * (1.0 - p) / trials + z * z / (4.0 * trials**2))
    margin /= denominator
    return [100.0 * (center - margin), 100.0 * (center + margin)]


def _time_table(
    rows: list[dict[str, object]], scenario: str, timeout_s: float, bin_width_s: float
) -> list[dict[str, object]]:
    total = len(rows)
    cumulative = 0
    table: list[dict[str, object]] = []
    bin_count = int(math.ceil(timeout_s / bin_width_s))
    for index in range(bin_count):
        lower = index * bin_width_s
        upper = min((index + 1) * bin_width_s, timeout_s)
        successes = sum(
            bool(row["success"])
            and (float(row["total_time_s"]) >= lower if index == 0 else float(row["total_time_s"]) > lower)
            and float(row["total_time_s"]) <= upper + 1e-9
            for row in rows
        )
        cumulative += successes
        table.append(
            {
                "scenario": scenario,
                "interval": f"{lower:g}-{upper:g}s",
                "interval_end_s": upper,
                "successes_in_interval": successes,
                "interval_success_rate_percent_of_all_trials": 100.0 * successes / total,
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


def _run_scenario(
    *,
    pgm_path: Path,
    output_dir: Path,
    scenario: str,
    episodes: int,
    seed: int,
    timeout_s: float,
    bin_width_s: float,
    workers: int,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    tasks: list[tuple[int, int, int | None]] = []
    for index in range(episodes):
        corner_id = index % 4 if scenario == "corner" else None
        # Separate scenario seed ranges while keeping every episode reproducible.
        episode_seed = seed + index + (1_000_000 if scenario == "corner" else 0)
        tasks.append((index + 1, episode_seed, corner_id))

    started = time.perf_counter()
    rows: list[dict[str, object]] = []
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(str(pgm_path), scenario, timeout_s),
    ) as executor:
        futures = [executor.submit(_run_episode, task) for task in tasks]
        for completed, future in enumerate(as_completed(futures), start=1):
            rows.append(future.result())
            if completed % 100 == 0 or completed == episodes:
                print(f"[{scenario}] completed {completed}/{episodes}", flush=True)
    runtime_s = time.perf_counter() - started
    rows.sort(key=lambda row: int(row["trial"]))

    successes = sum(bool(row["success"]) for row in rows)
    time_rows = _time_table(rows, scenario, timeout_s, bin_width_s)
    per_corner: dict[str, dict[str, int | float]] = {}
    if scenario == "corner":
        for name in HerdingEnv.CORNER_NAMES:
            selected = [row for row in rows if row["forced_corner_id"] == name]
            selected_successes = sum(bool(row["success"]) for row in selected)
            per_corner[name] = {
                "trials": len(selected),
                "successes": selected_successes,
                "success_rate_percent": 100.0 * selected_successes / len(selected),
            }

    successful_times = np.asarray(
        [float(row["total_time_s"]) for row in rows if bool(row["success"])],
        dtype=float,
    )
    summary: dict[str, object] = {
        "scenario": scenario,
        "algorithm": (
            "HerdingSupervisor rule-based expert with existing HerdingEnv corner logic"
        ),
        "immediate_siren": True,
        "trials": episodes,
        "seed_rule": (
            "base_seed + trial_index - 1 + 1000000" if scenario == "corner"
            else "base_seed + trial_index - 1"
        ),
        "base_seed": seed,
        "timeout_s": timeout_s,
        "successes": successes,
        "success_rate_percent": 100.0 * successes / episodes,
        "success_rate_95_percent_wilson_ci": _wilson(successes, episodes),
        "timeouts": sum(bool(row["timeout"]) for row in rows),
        "successful_time_mean_s": (
            float(successful_times.mean()) if successful_times.size else None
        ),
        "successful_time_median_s": (
            float(np.median(successful_times)) if successful_times.size else None
        ),
        "runtime_s": runtime_s,
        "spawn": (
            {
                "center_m": [2.8, 1.0],
                "radius_m": 1.0,
                "distribution": "uniform by area",
            }
            if scenario == "normal"
            else {
                "corners": list(HerdingEnv.CORNER_NAMES),
                "trials_per_corner": episodes // 4,
                "wall_offset_range_m": [0.20, 0.45],
                "distribution": "independent uniform x/y inward offsets",
                "existing_corner_opening_logic": True,
            }
        ),
        "per_corner": per_corner,
    }
    _write_csv(output_dir / "results.csv", rows)
    _write_csv(output_dir / "success_rate_by_10s.csv", time_rows)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary, time_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260710)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--normal-timeout-s", type=float, default=60.0)
    parser.add_argument("--corner-timeout-s", type=float, default=120.0)
    parser.add_argument("--bin-width-s", type=float, default=10.0)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("analysis/rule_based_1000_comparison"),
    )
    args = parser.parse_args()
    if args.episodes <= 0 or args.episodes % 4 != 0:
        parser.error("--episodes must be positive and divisible by four")
    if min(args.workers, args.normal_timeout_s, args.corner_timeout_s, args.bin_width_s) <= 0:
        parser.error("workers and time values must be positive")

    root = Path(__file__).resolve().parent
    pgm_path = root / "clean_map_horizontal_center_exit.pgm"
    output_root = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir
    normal_summary, normal_time = _run_scenario(
        pgm_path=pgm_path,
        output_dir=output_root / "normal_60s",
        scenario="normal",
        episodes=args.episodes,
        seed=args.seed,
        timeout_s=args.normal_timeout_s,
        bin_width_s=args.bin_width_s,
        workers=args.workers,
    )
    corner_summary, corner_time = _run_scenario(
        pgm_path=pgm_path,
        output_dir=output_root / "corner_120s",
        scenario="corner",
        episodes=args.episodes,
        seed=args.seed,
        timeout_s=args.corner_timeout_s,
        bin_width_s=args.bin_width_s,
        workers=args.workers,
    )

    comparison_rows = normal_time + corner_time
    _write_csv(output_root / "success_rate_comparison.csv", comparison_rows)
    summary_rows = [
        {
            "scenario": summary["scenario"],
            "trials": summary["trials"],
            "timeout_s": summary["timeout_s"],
            "successes": summary["successes"],
            "success_rate_percent": summary["success_rate_percent"],
            "timeouts": summary["timeouts"],
            "successful_time_mean_s": summary["successful_time_mean_s"],
            "successful_time_median_s": summary["successful_time_median_s"],
        }
        for summary in (normal_summary, corner_summary)
    ]
    _write_csv(output_root / "overall_comparison.csv", summary_rows)
    print("=" * 72)
    for row in summary_rows:
        print(
            f"{row['scenario']}: {row['successes']}/{row['trials']} "
            f"({row['success_rate_percent']:.2f}%), timeouts={row['timeouts']}"
        )
    print(f"outputs={output_root}")
    print("=" * 72)


if __name__ == "__main__":
    main()
