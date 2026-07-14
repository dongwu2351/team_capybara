from __future__ import annotations

from pathlib import Path
import argparse
import json
import time

import numpy as np

from learning.corner_control import CORNER_NAMES
from learning.data.dataset_writer import write_episode, write_metadata
from learning.envs import LearningHerdingEnv


REQUIRED_EPISODES_PER_CORNER = 25
REQUIRED_TOTAL_SUCCESSES = 95
REQUIRED_SUCCESSES_PER_CORNER = 23


def _json_default(value):
    if isinstance(value, (np.bool_, np.integer, np.floating)):
        return value.item()
    raise TypeError(f"Not JSON serializable: {type(value)!r}")


def collect_preflight(
    map_path: Path,
    output: Path,
    seed: int,
    episodes_per_corner: int = REQUIRED_EPISODES_PER_CORNER,
    enforce_gate: bool = True,
) -> dict:
    if enforce_gate and episodes_per_corner != REQUIRED_EPISODES_PER_CORNER:
        raise ValueError("the strict gate requires exactly 25 episodes per corner")
    trace_dir = output / "successful_traces"
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(
            f"{output} is not empty; use a fresh preflight run directory"
        )
    output.mkdir(parents=True, exist_ok=True)
    trace_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    env = LearningHerdingEnv(map_path, scenario="corner", seed=seed)
    rows: list[dict] = []
    seed_rows: list[dict] = []
    successful_trace_id = 0
    try:
        for corner_index, corner_name in enumerate(CORNER_NAMES):
            for local_episode in range(episodes_per_corner):
                episode_seed = seed + corner_index * 10_000 + local_episode
                seed_rows.append(
                    {
                        "corner_id": corner_index,
                        "corner": corner_name,
                        "local_episode": local_episode,
                        "seed": episode_seed,
                    }
                )
                _, reset_info = env.reset(
                    seed=episode_seed, options={"corner_index": corner_index}
                )
                observations: list[np.ndarray] = []
                actions: list[np.ndarray] = []
                phases: list[str] = []
                terminated = truncated = False
                info: dict = {}
                while not (terminated or truncated):
                    expert_action, phase = env.teaching_action()
                    observations.append(env._raw_observation())
                    actions.append(expert_action)
                    phases.append(phase)
                    _, _, terminated, truncated, info = env.step(expert_action)

                finite_trace = bool(
                    np.isfinite(np.asarray(observations)).all()
                    and np.isfinite(np.asarray(actions)).all()
                )
                nan_count = int(info["nan_count"]) + int(not finite_trace)
                row = {
                    "corner_id": corner_index,
                    "corner": corner_name,
                    "episode": local_episode,
                    "seed": episode_seed,
                    "success": bool(info["success"]),
                    "termination_reason": str(info["termination_reason"]),
                    "total_time_s": float(env.simulation.drive_time_s),
                    "corner_detection_time_s": info["corner_detection_time_s"],
                    "opening_hunter_id": info["opening_hunter_id"],
                    "opening_duration_s": float(info["opening_duration_s"]),
                    "opening_retry_count": int(info["opening_retry_count"]),
                    "opening_success": bool(info["opening_success"]),
                    "opening_path_found": bool(info["opening_path_found"]),
                    "corner_time_reward": float(info["corner_time_reward"]),
                    "hunter_collision_attempts": int(info["hunter_collision_attempts"]),
                    "map_out_of_bounds_targets": int(info["map_out_of_bounds_targets"]),
                    "unsafe_target_attempts": int(info["unsafe_target_attempts"]),
                    "nan_count": nan_count,
                    "spacing_error_m": float(info["formation_spacing_error"]),
                    "spacing_error_mean_m": float(info["spacing_error_mean_m"]),
                    "spacing_error_max_m": float(info["spacing_error_max_m"]),
                    "spacing_tolerance_m": float(info["spacing_tolerance_m"]),
                    "spacing_within_tolerance_rate_percent": float(
                        info["spacing_within_tolerance_rate_percent"]
                    ),
                    "spacing_accuracy_reward_mean": float(
                        info["spacing_accuracy_reward_mean"]
                    ),
                    "wall_blocked_frames": int(info["wall_blocked_frames"]),
                    "successful_trace_id": None,
                }
                if row["success"] and finite_trace:
                    row["successful_trace_id"] = successful_trace_id
                    metadata = {
                        **reset_info,
                        **row,
                        "dt": env.config.dt,
                        "observation_dim": env.config.observation_dim,
                        "teaching_source": "corner_priority_then_rule_expert",
                    }
                    write_episode(
                        trace_dir,
                        successful_trace_id,
                        np.asarray(observations),
                        np.asarray(actions),
                        np.asarray(phases),
                        True,
                        str(info["termination_reason"]),
                        metadata,
                    )
                    successful_trace_id += 1
                rows.append(row)
                with (output / "preflight_results.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row, default=_json_default) + "\n")
                recent = rows[-10:]
                print(
                    json.dumps(
                        {
                            "preflight_progress": {
                                "completed": len(rows),
                                "corner": corner_name,
                                "success": row["success"],
                                "recent_10_success_rate_percent": 100.0
                                * sum(item["success"] for item in recent)
                                / len(recent),
                            }
                        }
                    ),
                    flush=True,
                )
    finally:
        env.close()

    per_corner = {}
    for corner_name in CORNER_NAMES:
        selected = [row for row in rows if row["corner"] == corner_name]
        per_corner[corner_name] = {
            "episodes": len(selected),
            "successes": sum(row["success"] for row in selected),
            "success_rate_percent": 100.0
            * sum(row["success"] for row in selected)
            / max(1, len(selected)),
        }
    total_successes = sum(row["success"] for row in rows)
    collision_count = sum(row["hunter_collision_attempts"] for row in rows)
    out_of_bounds_count = sum(row["map_out_of_bounds_targets"] for row in rows)
    nan_count = sum(row["nan_count"] for row in rows)
    gate_checks = {
        "exactly_100_balanced_episodes": len(rows) == 100
        and all(item["episodes"] == 25 for item in per_corner.values()),
        "overall_success_at_least_95": total_successes >= REQUIRED_TOTAL_SUCCESSES,
        "each_corner_success_at_least_23": all(
            item["successes"] >= REQUIRED_SUCCESSES_PER_CORNER
            for item in per_corner.values()
        ),
        "hunter_collisions_zero": collision_count == 0,
        "map_out_of_bounds_zero": out_of_bounds_count == 0,
        "nan_zero": nan_count == 0,
    }
    passed = bool(all(gate_checks.values())) if enforce_gate else True
    summary = {
        "seed": seed,
        "episodes": len(rows),
        "successes": total_successes,
        "success_rate_percent": 100.0 * total_successes / max(1, len(rows)),
        "successful_traces": successful_trace_id,
        "per_corner": per_corner,
        "hunter_collision_attempts": collision_count,
        "map_out_of_bounds_targets": out_of_bounds_count,
        "nan_count": nan_count,
        "gate_enforced": enforce_gate,
        "gate_checks": gate_checks,
        "passed": passed,
        "runtime_s": time.perf_counter() - started,
    }
    (output / "seed_manifest.json").write_text(
        json.dumps({"base_seed": seed, "episodes": seed_rows}, indent=2),
        encoding="utf-8",
    )
    (output / "preflight_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    write_metadata(
        trace_dir,
        {
            "preflight_summary": str(output / "preflight_summary.json"),
            "seed_manifest": str(output / "seed_manifest.json"),
            "successful_traces": successful_trace_id,
            "observation_dim": len(observations[0]) if observations else None,
            "passed": passed,
        },
    )
    if passed and enforce_gate:
        (output / "PRECHECK_PASSED").write_text(
            json.dumps(
                {
                    "seed": seed,
                    "successes": total_successes,
                    "successful_traces": successful_trace_id,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the balanced 4x25 corner-opening gate and save successful teaching traces."
    )
    parser.add_argument(
        "--map", type=Path, default=Path("clean_map_horizontal_center_exit.pgm")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260710)
    parser.add_argument("--episodes-per-corner", type=int, default=25)
    parser.add_argument(
        "--no-gate",
        action="store_true",
        help="Development smoke only: skip fixed 100-episode thresholds.",
    )
    args = parser.parse_args()
    summary = collect_preflight(
        args.map,
        args.output,
        args.seed,
        episodes_per_corner=args.episodes_per_corner,
        enforce_gate=not args.no_gate,
    )
    print(json.dumps(summary, indent=2), flush=True)
    if not summary["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
