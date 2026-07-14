from __future__ import annotations

from pathlib import Path
import argparse
import csv
import json
import time

import numpy as np
import torch

from learning.corner_control import CORNER_NAMES
from learning.envs import LearningHerdingEnv
from learning.models import load_policy
from learning.normalization import NormalizationStats


def evaluate(
    model_path: Path,
    map_path: Path,
    scenario: str,
    episodes: int,
    seed: int,
    output: Path,
) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    recent_path = output / "recent_10_success.jsonl"
    recent_path.write_text("", encoding="utf-8")
    device = torch.device("cpu")
    model = load_policy(model_path, device)
    stats = NormalizationStats.load(model_path.with_name("normalization.json"))
    env = LearningHerdingEnv(
        map_path, scenario=scenario, seed=seed, normalization=stats
    )
    rows: list[dict] = []
    for episode in range(episodes):
        options = {"corner_index": episode % 4} if scenario == "corner" else None
        obs, _ = env.reset(seed=seed + episode, options=options)
        terminated = truncated = False
        inference: list[float] = []
        info: dict = {}
        while not (terminated or truncated):
            start = time.perf_counter()
            with torch.no_grad():
                action = (
                    model(torch.from_numpy(obs).to(device).unsqueeze(0))
                    .cpu()
                    .numpy()[0]
                )
            inference.append((time.perf_counter() - start) * 1000.0)
            obs, _, terminated, truncated, info = env.step(action)
        row = {
            "episode": episode,
            "seed": seed + episode,
            "success": bool(info["success"]),
            "timeout": info["termination_reason"] == "timeout",
            "scenario": info["scenario"],
            "corner": info["corner"],
            "corner_detection_time_s": info["corner_detection_time_s"],
            "opening_hunter_id": info["opening_hunter_id"],
            "opening_duration_s": info["opening_duration_s"],
            "opening_retry_count": info["opening_retry_count"],
            "opening_success": bool(info["opening_success"]),
            "opening_action_error_mean": info["opening_action_error_mean"],
            "corner_time_reward": info["corner_time_reward"],
            "fallback_count": info["fallback_count"],
            "opening_fallback_count": info["opening_fallback_count"],
            "hunter_collision_attempts": info["hunter_collision_attempts"],
            "map_out_of_bounds_targets": info["map_out_of_bounds_targets"],
            "nan_count": info["nan_count"],
            "wall_blocked_frames": info["wall_blocked_frames"],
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
            "total_time_s": env.simulation.drive_time_s,
            "inference_ms_mean": float(np.mean(inference)),
        }
        rows.append(row)
        recent = rows[-10:]
        rolling = {
            "episode": episode,
            "seed": seed + episode,
            "success": row["success"],
            "recent_window": len(recent),
            "recent_successes": sum(item["success"] for item in recent),
            "recent_success_rate_percent": 100.0
            * sum(item["success"] for item in recent)
            / len(recent),
        }
        with recent_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(rolling) + "\n")
        print(json.dumps({"evaluation_progress": rolling}), flush=True)
    env.close()

    if rows:
        with (output / "evaluation_results.csv").open(
            "w", newline="", encoding="utf-8-sig"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    times = np.asarray([row["total_time_s"] for row in rows], dtype=float)
    per_corner = {}
    for corner in CORNER_NAMES:
        selected = [row for row in rows if row["corner"] == corner]
        if selected:
            per_corner[corner] = {
                "episodes": len(selected),
                "successes": sum(row["success"] for row in selected),
                "success_rate_percent": 100.0
                * sum(row["success"] for row in selected)
                / len(selected),
            }
    summary = {
        "scenario": scenario,
        "episodes": episodes,
        "successes": sum(row["success"] for row in rows),
        "success_rate_percent": 100.0
        * sum(row["success"] for row in rows)
        / max(1, episodes),
        "per_corner": per_corner,
        "timeouts": sum(row["timeout"] for row in rows),
        "fallback_count": sum(row["fallback_count"] for row in rows),
        "opening_successes": sum(row["opening_success"] for row in rows),
        "hunter_collision_attempts": sum(
            row["hunter_collision_attempts"] for row in rows
        ),
        "map_out_of_bounds_targets": sum(
            row["map_out_of_bounds_targets"] for row in rows
        ),
        "nan_count": sum(row["nan_count"] for row in rows),
        "total_time_mean_s": float(times.mean()) if len(times) else 0.0,
        "total_time_rms_s": float(np.sqrt(np.mean(times**2))) if len(times) else 0.0,
        "spacing_error_mean_m": float(
            np.mean([row["spacing_error_mean_m"] for row in rows])
        )
        if rows
        else 0.0,
        "spacing_error_max_m": max(
            (row["spacing_error_max_m"] for row in rows), default=0.0
        ),
        "spacing_tolerance_m": env.config.spacing_tolerance_m,
        "spacing_within_tolerance_rate_percent": float(
            np.mean(
                [row["spacing_within_tolerance_rate_percent"] for row in rows]
            )
        )
        if rows
        else 0.0,
        "spacing_accuracy_reward_mean": float(
            np.mean([row["spacing_accuracy_reward_mean"] for row in rows])
        )
        if rows
        else 0.0,
        "inference_ms_mean": float(
            np.mean([row["inference_ms_mean"] for row in rows])
        )
        if rows
        else 0.0,
    }
    (output / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--map", type=Path, default=Path("clean_map_horizontal_center_exit.pgm")
    )
    parser.add_argument("--scenario", choices=("normal", "corner"), default="normal")
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20260710)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            evaluate(
                args.model,
                args.map,
                args.scenario,
                args.episodes,
                args.seed,
                args.output,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
