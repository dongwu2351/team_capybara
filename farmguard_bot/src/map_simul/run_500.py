from __future__ import annotations

from pathlib import Path
import argparse
import csv
import json
import math
import os
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np

from herding_control import ControllerConfig, HerdingSupervisor, OccupancyMap, Point2D
from herding_control.simulation import (
    SimulationConfig,
    TrialSimulation,
    generate_initial_state,
)


def rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def summarize(results: list[dict[str, object]]) -> dict[str, object]:
    scenarios = sorted({str(row["scenario"]) for row in results})
    summary: dict[str, object] = {"total_trials": len(results), "scenarios": {}}

    for scenario in scenarios + ["overall"]:
        subset = results if scenario == "overall" else [
            row for row in results if row["scenario"] == scenario
        ]
        successes = [row for row in subset if bool(row["success"])]

        def values(field: str) -> np.ndarray:
            data = [
                float(row[field])
                for row in successes
                if math.isfinite(float(row[field]))
            ]
            return np.asarray(data, dtype=float)

        def stats(field: str) -> dict[str, float]:
            array = values(field)
            if array.size == 0:
                return {"mean": math.nan, "rms": math.nan, "std": math.nan, "median": math.nan}
            return {
                "mean": float(array.mean()),
                "rms": rms(array),
                "std": float(array.std(ddof=0)),
                "median": float(np.median(array)),
            }

        entry = {
            "trials": len(subset),
            "successes": len(successes),
            "success_rate_percent": 100.0 * len(successes) / max(1, len(subset)),
            "formation_failures": sum(bool(row["formation_failed"]) for row in subset),
            "timeouts": sum(bool(row["timeout"]) for row in subset),
            "path_plan_failures": sum(int(row["control_path_failures"]) for row in subset),
            "quiet_visual_violation_trials": sum(
                int(row["quiet_visual_violation_frames"]) > 0 for row in subset
            ),
            "formation_time": stats("formation_time_s"),
            "drive_time": stats("drive_time_s"),
            "total_time": stats("total_time_s"),
            "path_speed": stats("animal_average_path_speed_mps"),
            "exit_progress_speed": stats("animal_exit_progress_speed_mps"),
            "path_efficiency": stats("animal_path_efficiency"),
            "cross_track": stats("animal_max_cross_track_m"),
            "turn_radius": stats("minimum_observed_turn_radius_m"),
            "spacing_error_max_m": max(float(row["maximum_spacing_error_m"]) for row in subset),
            "normal_alignment_min": min(float(row["minimum_normal_alignment"]) for row in subset),
            "measurement_error_mean_m": float(
                np.mean([float(row["measurement_error_mean_m"]) for row in subset])
            ),
            "measurement_error_max_m": max(
                float(row["measurement_error_max_m"]) for row in subset
            ),
        }
        summary["scenarios"][scenario] = entry

    return summary


def draw_trajectory(
    simulation: TrialSimulation,
    occupancy_map: OccupancyMap,
    supervisor: HerdingSupervisor,
    title: str,
    output_path: Path,
) -> None:
    image = occupancy_map.image
    extent = [0.0, occupancy_map.width_m, 0.0, occupancy_map.height_m]
    history = simulation.history
    animal = np.vstack([row["animal"] for row in history])
    hunters = np.stack([row["hunters"] for row in history])
    phases = [str(row["phase"]) for row in history]
    active_indices = [i for i, phase in enumerate(phases) if phase == "active"]
    active_index = active_indices[0] if active_indices else len(history) - 1

    fig, ax = plt.subplots(figsize=(13.0, 5.8))
    ax.imshow(
        image,
        cmap="gray",
        origin="upper",
        extent=extent,
        vmin=0,
        vmax=254,
    )
    ax.plot(animal[:, 0], animal[:, 1], linewidth=2.2, label="Animal")
    ax.plot(hunters[:, 0, 0], hunters[:, 0, 1], linewidth=1.7, label="Hunter 1")
    ax.plot(hunters[:, 1, 0], hunters[:, 1, 1], linewidth=1.7, label="Hunter 2")
    ax.scatter(*animal[0], s=80, marker="o", label="Animal start")
    ax.scatter(*animal[active_index], s=80, marker="s", label="Siren ON")
    ax.scatter(*animal[-1], s=140, marker="*", label="Animal end")
    ax.scatter(
        supervisor.exit_position.x,
        supervisor.exit_position.y,
        marker="D",
        s=90,
        label="Single center exit",
    )
    ax.plot(
        [hunters[active_index, 0, 0], hunters[active_index, 1, 0]],
        [hunters[active_index, 0, 1], hunters[active_index, 1, 1]],
        linestyle="--",
        linewidth=1.5,
        label="1.2m hunter line",
    )
    ax.set_xlim(0, occupancy_map.width_m)
    ax.set_ylim(0, occupancy_map.height_m)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title(title)
    ax.legend(loc="upper center", ncol=4, fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials-per-spawn", type=int, default=250)
    parser.add_argument("--seed", type=int, default=20260710)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    source_pgm = root.parent / "clean_map.pgm"
    processed_pgm = root / "clean_map_horizontal_center_exit.pgm"

    OccupancyMap.prepare_horizontal_map(
        source_pgm=source_pgm,
        output_pgm=processed_pgm,
        width_m=5.6,
        height_m=2.1,
        resolution=0.05,
        exit_center_x_m=2.8,
        exit_width_m=0.8,
        exit_side="bottom",
        simplify_rectangular_room=True,
    )
    occupancy_map = OccupancyMap.from_pgm(processed_pgm, resolution=0.05)
    occupancy_map.save_preview(root / "clean_map_horizontal_center_exit_preview.png")

    supervisor = HerdingSupervisor(
        occupancy_map,
        ControllerConfig(
            exit_x_m=2.8,
            exit_y_m=0.0,
            hunter_spacing_m=1.2,
            hunter_radius_m=0.2,
        ),
    )
    sim_config = SimulationConfig()

    spawn_centers = {
        "spawn_near_(1,1)": np.array([1.0, 1.0], dtype=float),
        "spawn_near_(3,1)": np.array([3.0, 1.0], dtype=float),
    }
    scenario_rng = np.random.default_rng(args.seed)
    results: list[dict[str, object]] = []
    representative_inputs: dict[str, tuple[object, int]] = {}

    start = time.perf_counter()
    for scenario_name, spawn_center in spawn_centers.items():
        for trial_index in range(args.trials_per_spawn):
            initial_state = generate_initial_state(
                occupancy_map,
                supervisor,
                spawn_center,
                scenario_rng,
                sim_config,
            )
            trial_seed = int(
                scenario_rng.integers(0, np.iinfo(np.int32).max)
            )
            simulation = TrialSimulation(
                occupancy_map,
                supervisor,
                initial_state,
                trial_seed,
                sim_config,
                save_history=False,
            )
            result = simulation.run()
            result.update(
                {
                    "scenario": scenario_name,
                    "trial": trial_index + 1,
                    "simulation_seed": trial_seed,
                }
            )
            results.append(result)
            if trial_index == 0:
                representative_inputs[scenario_name] = (initial_state, trial_seed)

    monte_carlo_runtime = time.perf_counter() - start
    summary = summarize(results)
    summary["monte_carlo_runtime_s"] = monte_carlo_runtime
    summary["map"] = {
        "source_pgm": str(source_pgm),
        "processed_pgm": str(processed_pgm),
        "width_m": occupancy_map.width_m,
        "height_m": occupancy_map.height_m,
        "resolution_m_per_px": occupancy_map.metadata.resolution,
        "exit": {"x": 2.8, "y": 0.0, "radius_m": 0.4},
    }

    results_csv = root / "pgm_controller_500_results.csv"
    with results_csv.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    summary_json = root / "pgm_controller_500_summary.json"
    summary_json.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Charts
    scenario_keys = ["spawn_near_(1,1)", "spawn_near_(3,1)", "overall"]
    labels = ["Spawn near (1,1)", "Spawn near (3,1)", "Overall"]
    entries = [summary["scenarios"][key] for key in scenario_keys]
    x = np.arange(3)

    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    bars = ax.bar(x, [entry["success_rate_percent"] for entry in entries])
    for bar in bars:
        value = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.8, f"{value:.1f}%", ha="center")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Success rate (%)")
    ax.set_title("Single center-exit PGM map: 500-trial success rate")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(root / "pgm_controller_500_success_rate.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    width = 0.34
    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    means = [entry["total_time"]["mean"] for entry in entries]
    rms_values = [entry["total_time"]["rms"] for entry in entries]
    bars_a = ax.bar(x - width / 2, means, width, label="Mean total time")
    bars_b = ax.bar(x + width / 2, rms_values, width, label="RMS total time")
    for bars_set in (bars_a, bars_b):
        for bar in bars_set:
            value = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.08, f"{value:.2f}s", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Time (s)")
    ax.set_title("PGM controller: mean and RMS completion time")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(root / "pgm_controller_500_mean_rms.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Representative trajectories rerun with history.
    for scenario_name, (initial_state, trial_seed) in representative_inputs.items():
        simulation = TrialSimulation(
            occupancy_map,
            supervisor,
            initial_state,
            trial_seed,
            sim_config,
            save_history=True,
        )
        trial_result = simulation.run()
        safe_name = scenario_name.replace("(", "").replace(")", "").replace(",", "_")
        draw_trajectory(
            simulation,
            occupancy_map,
            supervisor,
            (
                f"{scenario_name}: single center exit, "
                f"success={trial_result['success']}, total={trial_result['total_time_s']:.2f}s"
            ),
            root / f"{safe_name}_pgm_controller_trajectory.png",
        )

    # Short console summary.
    print("=" * 84)
    print(f"Processed map: {occupancy_map.width_m:.2f}m x {occupancy_map.height_m:.2f}m")
    print("Single exit: (2.80, 0.00), success radius 0.40m")
    for key, label in zip(scenario_keys, labels):
        entry = summary["scenarios"][key]
        print(f"[{label}]")
        print(
            f"  success={entry['successes']}/{entry['trials']} "
            f"({entry['success_rate_percent']:.2f}%)"
        )
        print(
            f"  total mean/RMS={entry['total_time']['mean']:.3f}s / "
            f"{entry['total_time']['rms']:.3f}s"
        )
        print(
            f"  drive mean/RMS={entry['drive_time']['mean']:.3f}s / "
            f"{entry['drive_time']['rms']:.3f}s"
        )
        print(
            f"  exit progress speed mean={entry['exit_progress_speed']['mean']:.3f}m/s"
        )
        print(
            f"  path failures={entry['path_plan_failures']}, "
            f"max spacing error={entry['spacing_error_max_m']:.9f}m"
        )
    print(f"Monte Carlo runtime: {monte_carlo_runtime:.3f}s")
    print("=" * 84)
    print(f"Results: {results_csv}")
    print(f"Summary: {summary_json}")


if __name__ == "__main__":
    main()
