from __future__ import annotations

from pathlib import Path
import json
import math

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from learning.corner_control import CORNER_NAMES
from learning.envs import LearningHerdingEnv
from learning.normalization import NormalizationStats


def _trajectory_artifacts(output: Path, rows: list[dict], map_width: float, map_height: float) -> None:
    import matplotlib.pyplot as plt

    successful = sorted(
        (row for row in rows if row["success"]), key=lambda row: row["total_time_s"]
    )
    best = successful[:5]
    failures = sorted(
        (row for row in rows if not row["success"]),
        key=lambda row: (row["exit_progress_m"], -row["total_time_s"]),
    )
    remaining = sorted(
        successful, key=lambda row: row["total_time_s"], reverse=True
    )
    worst = (failures + remaining)[:5]
    for group_name, selected in (("best", best), ("worst", worst)):
        group = output / group_name
        group.mkdir(parents=True, exist_ok=True)
        for rank, row in enumerate(selected, start=1):
            stem = f"{rank:02d}_{row['scenario']}_seed_{row['seed']}"
            payload = {key: value for key, value in row.items() if key != "trajectory"}
            payload["trajectory"] = row["trajectory"]
            (group / f"{stem}.json").write_text(
                json.dumps(payload, indent=2), encoding="utf-8"
            )
            trajectory = row["trajectory"]
            animal = np.asarray(trajectory["animal"])
            hunters = np.asarray(trajectory["hunters"])
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.set_xlim(0.0, map_width)
            ax.set_ylim(0.0, map_height)
            ax.plot(animal[:, 0], animal[:, 1], label="animal")
            ax.plot(hunters[:, 0, 0], hunters[:, 0, 1], label="hunter 1")
            ax.plot(hunters[:, 1, 0], hunters[:, 1, 1], label="hunter 2")
            ax.add_patch(
                plt.Rectangle((2.4, 0.0), 0.8, 0.8, fill=False, color="red")
            )
            ax.set_title(
                f"{group_name} #{rank}: success={row['success']}, "
                f"time={row['total_time_s']:.2f}s, seed={row['seed']}"
            )
            ax.legend(loc="upper center", ncol=3)
            ax.set_aspect("equal", adjustable="box")
            fig.tight_layout()
            fig.savefig(group / f"{stem}.png", dpi=150)
            plt.close(fig)


def _evaluate_scenario(
    model,
    map_path: Path,
    stats: NormalizationStats,
    scenario: str,
    episodes: int,
    seed: int,
    recent_log: Path,
    keep_trajectories: bool,
) -> tuple[dict, list[dict]]:
    env = LearningHerdingEnv(map_path, scenario, seed, stats)
    rows: list[dict] = []
    for episode in range(episodes):
        options = {"corner_index": episode % 4} if scenario == "corner" else None
        obs, _ = env.reset(seed=seed + episode, options=options)
        initial_distance = float(
            np.linalg.norm(env.simulation.animal_position - np.array([2.8, 0.0]))
        )
        trajectory = {"animal": [], "hunters": []}
        terminated = truncated = False
        info: dict = {}
        while not (terminated or truncated):
            if keep_trajectories:
                trajectory["animal"].append(env.simulation.animal_position.tolist())
                trajectory["hunters"].append(env.simulation.hunter_positions.tolist())
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
        final_distance = float(info["animal_to_exit_distance"])
        row = {
            "episode": episode,
            "seed": seed + episode,
            "scenario": scenario,
            "corner": info["corner"],
            "success": bool(info["success"]),
            "timeout": info["termination_reason"] == "timeout",
            "total_time_s": float(env.simulation.drive_time_s),
            "exit_progress_m": initial_distance - final_distance,
            "opening_success": bool(info["opening_success"]),
            "opening_duration_s": float(info["opening_duration_s"]),
            "fallback_count": int(info["fallback_count"]),
            "spacing_error_mean_m": float(info["spacing_error_mean_m"]),
            "spacing_error_max_m": float(info["spacing_error_max_m"]),
            "spacing_within_tolerance_rate_percent": float(
                info["spacing_within_tolerance_rate_percent"]
            ),
            "spacing_accuracy_reward_mean": float(
                info["spacing_accuracy_reward_mean"]
            ),
            "hunter_collision_attempts": int(info["hunter_collision_attempts"]),
            "map_out_of_bounds_targets": int(info["map_out_of_bounds_targets"]),
            "nan_count": int(info["nan_count"]),
            "trajectory": trajectory if keep_trajectories else None,
        }
        rows.append(row)
        recent = rows[-10:]
        with recent_log.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {
                        "scenario": scenario,
                        "episode": episode,
                        "seed": seed + episode,
                        "success": row["success"],
                        "recent_window": len(recent),
                        "recent_success_rate_percent": 100.0
                        * sum(item["success"] for item in recent)
                        / len(recent),
                    }
                )
                + "\n"
            )
    env.close()
    per_corner = {}
    if scenario == "corner":
        for corner in CORNER_NAMES:
            selected = [row for row in rows if row["corner"] == corner]
            per_corner[corner] = {
                "episodes": len(selected),
                "success_rate_percent": 100.0
                * sum(row["success"] for row in selected)
                / max(1, len(selected)),
            }
    summary = {
        "scenario": scenario,
        "episodes": episodes,
        "success_rate_percent": 100.0
        * sum(row["success"] for row in rows)
        / max(1, episodes),
        "recent_10_success_rate_percent": 100.0
        * sum(row["success"] for row in rows[-10:])
        / max(1, len(rows[-10:])),
        "per_corner": per_corner,
        "mean_time_s": float(np.mean([row["total_time_s"] for row in rows])),
        "fallback_count": sum(row["fallback_count"] for row in rows),
        "spacing_tolerance_m": env.config.spacing_tolerance_m,
        "spacing_error_mean_m": float(
            np.mean([row["spacing_error_mean_m"] for row in rows])
        ),
        "spacing_error_max_m": max(row["spacing_error_max_m"] for row in rows),
        "spacing_within_tolerance_rate_percent": float(
            np.mean(
                [row["spacing_within_tolerance_rate_percent"] for row in rows]
            )
        ),
        "spacing_accuracy_reward_mean": float(
            np.mean([row["spacing_accuracy_reward_mean"] for row in rows])
        ),
        "hunter_collision_attempts": sum(
            row["hunter_collision_attempts"] for row in rows
        ),
        "map_out_of_bounds_targets": sum(
            row["map_out_of_bounds_targets"] for row in rows
        ),
        "nan_count": sum(row["nan_count"] for row in rows),
    }
    return summary, rows


class DeterministicValidationCallback(BaseCallback):
    def __init__(
        self,
        map_path: Path,
        stats: NormalizationStats,
        output: Path,
        eval_freq: int,
        episodes: int,
        seed: int,
    ) -> None:
        super().__init__(verbose=0)
        self.map_path = Path(map_path)
        self.stats = stats
        self.output = Path(output)
        self.eval_freq = int(eval_freq)
        self.episodes = int(episodes)
        self.seed = int(seed)
        self.next_eval = self.eval_freq
        self.best_score = (-math.inf, -math.inf, -math.inf, -math.inf)
        self.history_path = self.output / "validation_history.jsonl"
        self.recent_path = self.output / "validation_recent_10.jsonl"

    def _on_training_start(self) -> None:
        self.history_path.write_text("", encoding="utf-8")
        self.recent_path.write_text("", encoding="utf-8")

    def _loss_metrics(self) -> dict:
        values = self.model.logger.name_to_value
        result = {}
        for key in (
            "train/loss",
            "train/policy_gradient_loss",
            "train/value_loss",
            "train/entropy_loss",
            "train/explained_variance",
            "train/approx_kl",
            "train/clip_fraction",
        ):
            value = values.get(key)
            if value is not None:
                result[key.split("/", 1)[1]] = float(value)
        return result

    def _on_step(self) -> bool:
        if self.num_timesteps < self.next_eval:
            return True
        step = self.next_eval
        self.next_eval += self.eval_freq
        keep_trajectories = step >= 200_000
        evaluation_dir = self.output / "evaluations" / f"step_{step:09d}"
        evaluation_dir.mkdir(parents=True, exist_ok=True)
        normal, normal_rows = _evaluate_scenario(
            self.model,
            self.map_path,
            self.stats,
            "normal",
            self.episodes,
            self.seed,
            self.recent_path,
            keep_trajectories,
        )
        corner, corner_rows = _evaluate_scenario(
            self.model,
            self.map_path,
            self.stats,
            "corner",
            self.episodes,
            self.seed + 1_000_000,
            self.recent_path,
            keep_trajectories,
        )
        row = {
            "step": step,
            "seed": self.seed,
            "normal": normal,
            "corner": corner,
            "losses": self._loss_metrics(),
        }
        (evaluation_dir / "evaluation_summary.json").write_text(
            json.dumps(row, indent=2), encoding="utf-8"
        )
        with self.history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        score = (
            min(normal["success_rate_percent"], corner["success_rate_percent"]),
            normal["success_rate_percent"] + corner["success_rate_percent"],
            min(
                normal["spacing_within_tolerance_rate_percent"],
                corner["spacing_within_tolerance_rate_percent"],
            ),
            -max(
                normal["spacing_error_mean_m"],
                corner["spacing_error_mean_m"],
            ),
        )
        if score > self.best_score:
            self.best_score = score
            self.model.save(self.output / "best_model")
            (self.output / "best_model_metrics.json").write_text(
                json.dumps(row, indent=2), encoding="utf-8"
            )
        if keep_trajectories:
            _trajectory_artifacts(
                evaluation_dir / "trajectories",
                normal_rows + corner_rows,
                map_width=5.6,
                map_height=2.1,
            )
        print(json.dumps({"ppo_validation": row}), flush=True)
        return True
