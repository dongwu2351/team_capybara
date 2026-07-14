from __future__ import annotations

from pathlib import Path
import argparse
import csv
import json
import math

from stable_baselines3 import PPO

from learning.corner_control import CORNER_NAMES
from learning.envs import LearningHerdingEnv
from learning.normalization import NormalizationStats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--normalization", type=Path, required=True)
    parser.add_argument(
        "--map", type=Path, default=Path("clean_map_horizontal_center_exit.pgm")
    )
    parser.add_argument("--scenario", choices=("normal", "corner"), required=True)
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    recent_path = args.output / "recent_10_success.jsonl"
    recent_path.write_text("", encoding="utf-8")
    stats = NormalizationStats.load(args.normalization)
    env = LearningHerdingEnv(args.map, args.scenario, args.seed, stats)
    model = PPO.load(args.model, device="cpu")
    rows: list[dict] = []
    for episode in range(args.episodes):
        options = {"corner_index": episode % 4} if args.scenario == "corner" else None
        obs, _ = env.reset(seed=args.seed + episode, options=options)
        done = False
        info: dict = {}
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        row = {
            "episode": episode,
            "seed": args.seed + episode,
            "success": bool(info["success"]),
            "timeout": info["termination_reason"] == "timeout",
            "corner": info["corner"],
            "total_time_s": env.simulation.drive_time_s,
            "opening_hunter_id": info["opening_hunter_id"],
            "opening_duration_s": info["opening_duration_s"],
            "opening_retry_count": info["opening_retry_count"],
            "opening_success": bool(info["opening_success"]),
            "corner_time_reward": info["corner_time_reward"],
            "fallback_count": info["fallback_count"],
            "spacing_error_m": info["formation_spacing_error"],
            "spacing_error_mean_m": info["spacing_error_mean_m"],
            "spacing_error_max_m": info["spacing_error_max_m"],
            "spacing_tolerance_m": info["spacing_tolerance_m"],
            "spacing_within_tolerance_rate_percent": info[
                "spacing_within_tolerance_rate_percent"
            ],
            "spacing_accuracy_reward_mean": info[
                "spacing_accuracy_reward_mean"
            ],
            "hunter_collision_attempts": info["hunter_collision_attempts"],
            "map_out_of_bounds_targets": info["map_out_of_bounds_targets"],
            "nan_count": info["nan_count"],
            "wall_blocked_frames": info["wall_blocked_frames"],
        }
        rows.append(row)
        recent = rows[-10:]
        rolling = {
            "episode": episode,
            "seed": row["seed"],
            "success": row["success"],
            "recent_window": len(recent),
            "recent_success_rate_percent": 100.0
            * sum(item["success"] for item in recent)
            / len(recent),
        }
        with recent_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(rolling) + "\n")
        print(json.dumps({"evaluation_progress": rolling}), flush=True)

    with (args.output / "evaluation_results.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    per_corner = {}
    for corner in CORNER_NAMES:
        selected = [row for row in rows if row["corner"] == corner]
        if selected:
            per_corner[corner] = {
                "episodes": len(selected),
                "success_rate_percent": 100.0
                * sum(row["success"] for row in selected)
                / len(selected),
            }
    summary = {
        "scenario": args.scenario,
        "episodes": args.episodes,
        "successes": sum(row["success"] for row in rows),
        "success_rate_percent": 100.0
        * sum(row["success"] for row in rows)
        / args.episodes,
        "per_corner": per_corner,
        "timeouts": sum(row["timeout"] for row in rows),
        "opening_successes": sum(row["opening_success"] for row in rows),
        "total_time_mean_s": sum(row["total_time_s"] for row in rows) / len(rows),
        "total_time_rms_s": math.sqrt(
            sum(row["total_time_s"] ** 2 for row in rows) / len(rows)
        ),
        "fallback_count": sum(row["fallback_count"] for row in rows),
        "spacing_error_mean_m": sum(row["spacing_error_mean_m"] for row in rows)
        / len(rows),
        "spacing_error_max_m": max(row["spacing_error_max_m"] for row in rows),
        "spacing_tolerance_m": env.config.spacing_tolerance_m,
        "spacing_within_tolerance_rate_percent": sum(
            row["spacing_within_tolerance_rate_percent"] for row in rows
        )
        / len(rows),
        "spacing_accuracy_reward_mean": sum(
            row["spacing_accuracy_reward_mean"] for row in rows
        )
        / len(rows),
        "hunter_collision_attempts": sum(
            row["hunter_collision_attempts"] for row in rows
        ),
        "map_out_of_bounds_targets": sum(
            row["map_out_of_bounds_targets"] for row in rows
        ),
        "nan_count": sum(row["nan_count"] for row in rows),
    }
    (args.output / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    env.close()


if __name__ == "__main__":
    main()
