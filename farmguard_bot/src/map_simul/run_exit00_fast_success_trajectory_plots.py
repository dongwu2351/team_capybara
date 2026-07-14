from __future__ import annotations

"""Select and plot ten fast successes for the exit-(0,0) experiment."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from herding_control import OccupancyMap
from run_exit00_fixed_spawn_comparison import (
    ACTIVE_CORNER_IDS,
    EXIT_POINT,
    FIXED_HUNTERS,
    HerdingEnv,
    Exit00FixedSpawnEnv,
    _run_scenario,
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def _select_successes(
    rows: list[dict[str, str]], scenario: str, count: int, minimum_time_s: float
) -> list[dict[str, str]]:
    successes = sorted(
        (
            row
            for row in rows
            if row["success"] == "True"
            and row["timeout"] == "False"
            and row["initial_inside_success_area"] == "False"
            and float(row["total_time_s"]) >= minimum_time_s
        ),
        key=lambda row: (float(row["total_time_s"]), int(row["trial"])),
    )
    if scenario == "normal":
        return successes[:count]

    selected: list[dict[str, str]] = []
    for corner_id in ACTIVE_CORNER_IDS:
        corner_name = HerdingEnv.CORNER_NAMES[corner_id]
        corner_rows = [
            row for row in successes if row["forced_corner_id"] == corner_name
        ]
        if corner_rows:
            selected.append(corner_rows[0])
    selected_trials = {int(row["trial"]) for row in selected}
    for row in successes:
        if len(selected) >= count:
            break
        trial = int(row["trial"])
        if trial not in selected_trials:
            selected.append(row)
            selected_trials.add(trial)
    return sorted(selected, key=lambda row: float(row["total_time_s"]))[:count]


def _replay(
    pgm_path: Path, scenario: str, timeout_s: float, row: dict[str, str]
) -> tuple[Exit00FixedSpawnEnv, bool, bool]:
    env = Exit00FixedSpawnEnv(
        str(pgm_path), scenario=scenario, timeout_s=timeout_s, record_history=True
    )
    corner_name = row.get("forced_corner_id") or ""
    corner_id = HerdingEnv.CORNER_NAMES.index(corner_name) if corner_name else None
    reset = env.reset_rule_based(
        episode_seed=int(row["episode_seed"]), corner_id=corner_id
    )
    success = bool(reset["initial_inside_success_area"])
    timeout = False
    while not success and not timeout:
        success, timeout = env.step_rule_based()
    return env, success, timeout


def _draw(
    *, env: Exit00FixedSpawnEnv, scenario: str, rank: int,
    row: dict[str, str], output: Path,
) -> None:
    animal = np.vstack([np.asarray(item["animal"]) for item in env.trajectory])
    hunters = np.stack([np.asarray(item["hunters"]) for item in env.trajectory])
    fig, ax = plt.subplots(figsize=(13.5, 5.6))
    ax.imshow(
        np.flipud(env.map.image),
        cmap="gray",
        origin="lower",
        extent=(0.0, env.map.width_m, 0.0, env.map.height_m),
        alpha=0.55,
    )
    ax.add_patch(
        Rectangle(
            (0.0, 0.0), 0.8, 0.8,
            facecolor="tab:red", edgecolor="tab:red",
            linewidth=1.4, alpha=0.13, label="Success area",
        )
    )
    ax.plot(animal[:, 0], animal[:, 1], linewidth=2.6, label="Animal")
    ax.plot(hunters[:, 0, 0], hunters[:, 0, 1], linewidth=1.8, label="Hunter 1")
    ax.plot(hunters[:, 1, 0], hunters[:, 1, 1], linewidth=1.8, label="Hunter 2")
    ax.scatter(*animal[0], marker="o", s=80, color="tab:blue", label="Animal start")
    ax.scatter(*animal[0], marker="s", s=65, color="tab:orange", label="Siren ON (t=0)")
    ax.scatter(*animal[-1], marker="*", s=145, color="tab:green", label="Animal end")
    ax.scatter(*EXIT_POINT, marker="D", s=105, color="tab:red", label="Exit (0,0)")
    ax.scatter(
        FIXED_HUNTERS[:, 0], FIXED_HUNTERS[:, 1],
        marker="^", s=60, color=["tab:orange", "tab:green"],
        label="Fixed hunter starts",
    )
    ax.plot(
        hunters[0, :, 0], hunters[0, :, 1],
        linestyle="--", color="tab:red", linewidth=1.4, alpha=0.75,
        label="Initial hunter line",
    )
    ax.plot(
        hunters[-1, :, 0], hunters[-1, :, 1],
        linestyle=":", color="tab:purple", linewidth=1.7, alpha=0.85,
        label="Final hunter line",
    )
    corner = row.get("forced_corner_id") or ""
    corner_text = f", corner={corner}" if corner else ""
    ax.set_title(
        f"{scenario} rank={rank}, trial={row['trial']}{corner_text}, "
        f"success=True, total={env.simulation.drive_time_s:.2f}s"
    )
    ax.set_xlim(0.0, env.map.width_m)
    ax.set_ylim(0.0, env.map.height_m)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.grid(alpha=0.22)
    ax.legend(loc="upper center", ncol=5, fontsize=8)
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _overview(paths: list[Path], output: Path) -> None:
    columns = 2
    rows = int(np.ceil(len(paths) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(16, 4.8 * rows))
    flat = np.asarray(axes, dtype=object).reshape(-1)
    for axis, path in zip(flat, paths):
        axis.imshow(plt.imread(path))
        axis.set_title(path.stem, fontsize=10)
        axis.axis("off")
    for axis in flat[len(paths):]:
        axis.axis("off")
    fig.tight_layout()
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--plots-per-scenario", type=int, default=5)
    parser.add_argument("--minimum-time-s", type=float, default=5.0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260710)
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("analysis/exit00_fixed_spawn_fast_success_100"),
    )
    args = parser.parse_args()
    if (
        args.trials <= 0
        or args.plots_per_scenario <= 0
        or args.minimum_time_s < 0.0
        or args.workers <= 0
    ):
        parser.error("trial/plot/worker counts must be positive")

    root = Path(__file__).resolve().parent
    output_root = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir
    output_root.mkdir(parents=True, exist_ok=True)
    pgm_path = output_root / "clean_map_exit_00.pgm"
    OccupancyMap.prepare_horizontal_map(
        root / "clean_map.pgm",
        pgm_path,
        width_m=5.6,
        height_m=2.1,
        resolution=0.05,
        exit_center_x_m=0.0,
        exit_width_m=0.8,
        exit_side="bottom",
        simplify_rectangular_room=True,
    )

    manifest: list[dict[str, object]] = []
    plot_paths: list[Path] = []
    for scenario, timeout_s in (("normal", 60.0), ("corner", 120.0)):
        scenario_dir = output_root / f"{scenario}_{int(timeout_s)}s"
        summary, _ = _run_scenario(
            pgm_path=pgm_path,
            output_dir=scenario_dir,
            scenario=scenario,
            episodes=args.trials,
            seed=args.seed,
            timeout_s=timeout_s,
            workers=args.workers,
        )
        candidates = _read_csv(scenario_dir / "results.csv")
        selected = _select_successes(
            candidates, scenario, args.plots_per_scenario, args.minimum_time_s
        )
        if len(selected) < args.plots_per_scenario:
            raise RuntimeError(
                f"Only {len(selected)} {scenario} cases met the selection criteria"
            )
        plot_dir = scenario_dir / "selected_success_plots"
        plot_dir.mkdir(parents=True, exist_ok=True)
        for old in plot_dir.glob("*.png"):
            old.unlink()
        for rank, row in enumerate(selected, start=1):
            env, success, timeout = _replay(pgm_path, scenario, timeout_s, row)
            original_time = float(row["total_time_s"])
            replay_time = float(env.simulation.drive_time_s)
            if (
                not success
                or timeout
                or abs(original_time - replay_time) > 1e-9
            ):
                raise RuntimeError(
                    f"Replay mismatch: {scenario} trial={row['trial']} "
                    f"original={original_time}, replay={replay_time}"
                )
            corner_suffix = (
                f"_{row['forced_corner_id']}" if row.get("forced_corner_id") else ""
            )
            png = plot_dir / (
                f"rank_{rank:02d}_trial_{int(row['trial']):03d}"
                f"{corner_suffix}_{replay_time:.2f}s.png"
            )
            _draw(env=env, scenario=scenario, rank=rank, row=row, output=png)
            frame_count = len(env.trajectory)
            env.close()
            plot_paths.append(png)
            manifest.append(
                {
                    "scenario": scenario,
                    "rank": rank,
                    "trial": int(row["trial"]),
                    "episode_seed": int(row["episode_seed"]),
                    "corner": row.get("forced_corner_id") or None,
                    "success": True,
                    "total_time_s": replay_time,
                    "trajectory_frames": frame_count,
                    "png": str(png),
                    "successes_in_100_trials": summary["successes"],
                    "success_rate_percent": summary["success_rate_percent"],
                }
            )

    with (output_root / "selected_success_manifest.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(manifest[0].keys()))
        writer.writeheader()
        writer.writerows(manifest)
    (output_root / "selected_success_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _overview(plot_paths, output_root / "selected_10_success_overview.png")
    print(f"created {len(plot_paths)} selected success plots in {output_root}")


if __name__ == "__main__":
    main()
