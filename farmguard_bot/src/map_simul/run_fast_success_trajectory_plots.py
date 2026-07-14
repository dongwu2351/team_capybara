from __future__ import annotations

"""Run 100 trials per scenario and plot the fastest successful trajectories."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from herding_control import OccupancyMap
from run_rule_based_scenario_comparison import (
    HerdingEnv,
    _expert_transformer_action,
    _run_scenario,
)


def _read_results(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def _select_fast_successes(
    rows: list[dict[str, str]], scenario: str, count: int, minimum_time_s: float
) -> list[dict[str, str]]:
    successes = sorted(
        (
            row
            for row in rows
            if row["success"] == "True"
            and float(row["total_time_s"]) >= minimum_time_s
        ),
        key=lambda row: (float(row["total_time_s"]), int(row["trial"])),
    )
    if scenario != "corner":
        return successes[:count]

    # Show at least one fastest success from each corner before filling any
    # remaining slots with the globally fastest unselected cases.
    selected: list[dict[str, str]] = []
    for corner_name in HerdingEnv.CORNER_NAMES:
        corner_rows = [
            row for row in successes if row["forced_corner_id"] == corner_name
        ]
        if corner_rows:
            selected.append(corner_rows[0])
    selected_trials = {int(row["trial"]) for row in selected}
    for row in successes:
        if len(selected) >= count:
            break
        if int(row["trial"]) not in selected_trials:
            selected.append(row)
            selected_trials.add(int(row["trial"]))
    return sorted(selected, key=lambda row: float(row["total_time_s"]))[:count]


def _replay(
    pgm_path: Path, scenario: str, timeout_s: float, row: dict[str, str]
) -> tuple[dict[str, object], list[dict[str, np.ndarray | float]]]:
    env = HerdingEnv(
        str(pgm_path), scenario=scenario, record_history=True
    )
    env.NORMAL_TIMEOUT_S = timeout_s
    env.CORNER_TIMEOUT_S = timeout_s
    env._observation = lambda measured: np.empty(0, dtype=np.uint8)
    corner_name = row.get("forced_corner_id") or ""
    corner_id = (
        HerdingEnv.CORNER_NAMES.index(corner_name)
        if scenario == "corner"
        else None
    )
    options = {"corner_id": corner_id} if corner_id is not None else None
    env.reset(seed=int(row["episode_seed"]), options=options)
    terminated = truncated = False
    info: dict[str, object] = {}
    while not (terminated or truncated):
        action = _expert_transformer_action(env)
        _, _, terminated, truncated, info = env.step(action)
    metrics = dict(info["episode_metrics"])
    trajectory = list(env.trajectory)
    env.close()
    return metrics, trajectory


def _plot_trajectory(
    *,
    occupancy_map: OccupancyMap,
    trajectory: list[dict[str, np.ndarray | float]],
    metrics: dict[str, object],
    scenario: str,
    trial: int,
    seed: int,
    output: Path,
) -> None:
    animal = np.vstack([np.asarray(item["animal"]) for item in trajectory])
    hunters = np.stack([np.asarray(item["hunters"]) for item in trajectory])
    fig, ax = plt.subplots(figsize=(13.5, 5.6))
    ax.imshow(
        np.flipud(occupancy_map.image),
        cmap="gray",
        extent=(0.0, occupancy_map.width_m, 0.0, occupancy_map.height_m),
        origin="lower",
        vmin=0,
        vmax=254,
        alpha=0.55,
    )
    ax.add_patch(
        Rectangle(
            (2.4, 0.0), 0.8, 0.8,
            facecolor="tab:red", alpha=0.12,
            edgecolor="tab:red", linewidth=1.5,
            label="Success area",
        )
    )
    ax.plot(animal[:, 0], animal[:, 1], linewidth=2.6, label="Animal")
    ax.plot(hunters[:, 0, 0], hunters[:, 0, 1], linewidth=1.8, label="Hunter 1")
    ax.plot(hunters[:, 1, 0], hunters[:, 1, 1], linewidth=1.8, label="Hunter 2")
    ax.scatter(*animal[0], s=85, marker="o", color="tab:blue", label="Animal start")
    ax.scatter(*animal[0], s=70, marker="s", color="tab:orange", label="Siren ON (t=0)")
    ax.scatter(*animal[-1], s=150, marker="*", color="tab:green", label="Animal end")
    ax.scatter(2.8, 0.0, s=110, marker="D", color="tab:red", label="Exit center")
    ax.scatter(
        hunters[0, :, 0], hunters[0, :, 1],
        s=48, marker="^", color=("tab:orange", "tab:green"),
        label="Hunter starts",
    )
    ax.plot(
        hunters[0, :, 0], hunters[0, :, 1],
        linestyle="--", linewidth=1.4, color="tab:red", alpha=0.75,
        label="Initial hunter line",
    )
    ax.plot(
        hunters[-1, :, 0], hunters[-1, :, 1],
        linestyle=":", linewidth=1.7, color="tab:purple", alpha=0.85,
        label="Final hunter line",
    )
    corner = metrics.get("corner_id") or ""
    corner_text = f", corner={corner}" if scenario == "corner" else ""
    ax.set_title(
        f"{scenario} fast success: trial={trial}, seed={seed}{corner_text}, "
        f"success={metrics['success']}, total={float(metrics['total_time_s']):.2f}s"
    )
    ax.set_xlim(0.0, occupancy_map.width_m)
    ax.set_ylim(0.0, occupancy_map.height_m)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.grid(alpha=0.22)
    ax.legend(loc="upper center", ncol=5, fontsize=8)
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _overview(image_paths: list[Path], output: Path) -> None:
    columns = 2
    rows = int(np.ceil(len(image_paths) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(16, 4.8 * rows))
    axes_array = np.asarray(axes, dtype=object).reshape(-1)
    for axis, path in zip(axes_array, image_paths):
        axis.imshow(plt.imread(path))
        axis.set_title(path.stem, fontsize=10)
        axis.axis("off")
    for axis in axes_array[len(image_paths):]:
        axis.axis("off")
    fig.tight_layout()
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--plots-per-scenario", type=int, default=5)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260710)
    parser.add_argument("--minimum-plot-time-s", type=float, default=5.0)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("analysis/fast_success_trajectory_100"),
    )
    args = parser.parse_args()
    if args.trials <= 0 or args.trials % 4 != 0:
        parser.error("--trials must be positive and divisible by four")
    if (
        args.plots_per_scenario <= 0
        or args.workers <= 0
        or args.minimum_plot_time_s < 0.0
    ):
        parser.error("plot and worker counts must be positive")

    root = Path(__file__).resolve().parent
    pgm_path = root / "clean_map_horizontal_center_exit.pgm"
    output_root = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir
    occupancy_map = OccupancyMap.from_pgm(pgm_path, resolution=0.05)
    all_plots: list[Path] = []
    manifest: list[dict[str, object]] = []

    for scenario, timeout_s, seed_offset in (
        ("normal", 60.0, 0),
        ("corner", 120.0, 0),
    ):
        scenario_dir = output_root / f"{scenario}_{int(timeout_s)}s"
        summary, _ = _run_scenario(
            pgm_path=pgm_path,
            output_dir=scenario_dir,
            scenario=scenario,
            episodes=args.trials,
            seed=args.seed + seed_offset,
            timeout_s=timeout_s,
            bin_width_s=10.0,
            workers=args.workers,
        )
        rows = _read_results(scenario_dir / "results.csv")
        selected = _select_fast_successes(
            rows, scenario, args.plots_per_scenario, args.minimum_plot_time_s
        )
        if len(selected) < args.plots_per_scenario:
            raise RuntimeError(
                f"Only {len(selected)} {scenario} successes met the minimum "
                f"plot time {args.minimum_plot_time_s}s"
            )
        plot_dir = scenario_dir / "fast_success_plots"
        plot_dir.mkdir(parents=True, exist_ok=True)
        for old_plot in plot_dir.glob("*.png"):
            old_plot.unlink()
        for rank, row in enumerate(selected, start=1):
            metrics, trajectory = _replay(pgm_path, scenario, timeout_s, row)
            original_time = float(row["total_time_s"])
            replay_time = float(metrics["total_time_s"])
            if not bool(metrics["success"]) or abs(original_time - replay_time) > 1e-9:
                raise RuntimeError(
                    f"Replay mismatch for {scenario} trial {row['trial']}: "
                    f"original={original_time}, replay={replay_time}"
                )
            corner_suffix = (
                f"_{row['forced_corner_id']}" if scenario == "corner" else ""
            )
            output = plot_dir / (
                f"rank_{rank:02d}_trial_{int(row['trial']):03d}"
                f"{corner_suffix}_{replay_time:.2f}s.png"
            )
            _plot_trajectory(
                occupancy_map=occupancy_map,
                trajectory=trajectory,
                metrics=metrics,
                scenario=scenario,
                trial=int(row["trial"]),
                seed=int(row["episode_seed"]),
                output=output,
            )
            all_plots.append(output)
            manifest.append(
                {
                    "scenario": scenario,
                    "rank": rank,
                    "trial": int(row["trial"]),
                    "episode_seed": int(row["episode_seed"]),
                    "corner": row.get("forced_corner_id") or None,
                    "success": True,
                    "total_time_s": replay_time,
                    "trajectory_frames": len(trajectory),
                    "png": str(output),
                    "scenario_success_rate_percent": summary["success_rate_percent"],
                }
            )

    output_root.mkdir(parents=True, exist_ok=True)
    with (output_root / "fast_success_manifest.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(manifest[0].keys()))
        writer.writeheader()
        writer.writerows(manifest)
    (output_root / "fast_success_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _overview(all_plots, output_root / "fast_success_overview.png")
    print(f"created {len(all_plots)} trajectory plots in {output_root}")


if __name__ == "__main__":
    main()
