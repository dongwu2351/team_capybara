from __future__ import annotations

from pathlib import Path
import argparse
import json
import shutil

import numpy as np
import torch

from learning.data.dataset_writer import write_episode
from learning.config import LearningConfig
from learning.envs import LearningHerdingEnv
from learning.models import load_policy
from learning.normalization import NormalizationStats
from learning.train_bc import train


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--initial-model", type=Path, required=True)
    parser.add_argument("--expert-dataset", type=Path, default=Path("datasets/expert"))
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--episodes-per-iteration", type=int, default=800)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument(
        "--map", type=Path, default=Path("clean_map_horizontal_center_exit.pgm")
    )
    parser.add_argument("--seed", type=int, default=20260710)
    parser.add_argument("--output", type=Path, default=Path("models/dagger"))
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Explicitly allow an existing combined dataset; fresh is the default.",
    )
    args = parser.parse_args()

    combined = args.output / "combined_dataset"
    existing = list(combined.glob("episode_*.npz")) if combined.exists() else []
    if existing and not args.resume:
        raise FileExistsError(
            f"{combined} contains {len(existing)} episodes; use a fresh output or --resume"
        )
    combined.mkdir(parents=True, exist_ok=True)
    if not existing:
        sources = sorted(args.expert_dataset.glob("episode_*.npz"))
        if not sources:
            raise FileNotFoundError(f"no expert episodes found in {args.expert_dataset}")
        for source in sources:
            shutil.copy2(source, combined / source.name)

    current = args.initial_model
    stats = NormalizationStats.load(current.with_name("normalization.json"))
    if stats.mean.shape != (LearningConfig().observation_dim,):
        raise ValueError(
            "initial model is not a fresh 70 cm-corner model (observation dimension mismatch)"
        )
    history: list[dict] = []
    next_id = len(list(combined.glob("episode_*.npz")))
    for iteration in range(args.iterations):
        beta = max(0.0, 0.8 - 0.2 * iteration)
        model = load_policy(current, "cpu")
        rng = np.random.default_rng(args.seed + iteration * 100_000)
        episode_rows: list[dict] = []
        for episode in range(args.episodes_per_iteration):
            scenario = (
                "normal" if episode < args.episodes_per_iteration // 2 else "corner"
            )
            episode_seed = args.seed + iteration * 100_000 + episode
            env = LearningHerdingEnv(args.map, scenario=scenario, seed=episode_seed)
            env.reset(seed=episode_seed)
            observations: list[np.ndarray] = []
            labels: list[np.ndarray] = []
            phases: list[str] = []
            terminated = truncated = False
            info: dict = {}
            while not (terminated or truncated):
                expert, teaching_phase = env.teaching_action()
                raw = env._raw_observation()
                with torch.no_grad():
                    policy = (
                        model(torch.from_numpy(stats.normalize(raw)).unsqueeze(0))
                        .cpu()
                        .numpy()[0]
                    )
                action = expert if rng.random() < beta else policy
                observations.append(raw)
                labels.append(expert)
                phases.append(teaching_phase)
                _, _, terminated, truncated, info = env.step(action)
            metadata = {
                "iteration": iteration,
                "beta": beta,
                "seed": episode_seed,
                "scenario": scenario,
                "corner": info["corner"],
                "corner_detection_time_s": info["corner_detection_time_s"],
                "opening_hunter_id": info["opening_hunter_id"],
                "opening_duration_s": info["opening_duration_s"],
                "opening_retry_count": info["opening_retry_count"],
                "opening_success": info["opening_success"],
                "spacing_tolerance_m": info["spacing_tolerance_m"],
                "spacing_within_tolerance_rate_percent": info[
                    "spacing_within_tolerance_rate_percent"
                ],
                "spacing_accuracy_reward_mean": info[
                    "spacing_accuracy_reward_mean"
                ],
            }
            write_episode(
                combined,
                next_id,
                np.asarray(observations),
                np.asarray(labels),
                np.asarray(phases),
                bool(info["success"]),
                str(info["termination_reason"]),
                metadata,
            )
            next_id += 1
            episode_rows.append(
                {
                    "episode": episode,
                    "seed": episode_seed,
                    "scenario": scenario,
                    "success": bool(info["success"]),
                    "corner": info["corner"],
                    "opening_success": bool(info["opening_success"]),
                    "opening_duration_s": float(info["opening_duration_s"]),
                }
            )
            recent = episode_rows[-10:]
            print(
                json.dumps(
                    {
                        "dagger_collection": {
                            **episode_rows[-1],
                            "recent_10_success_rate_percent": 100.0
                            * sum(row["success"] for row in recent)
                            / len(recent),
                        }
                    }
                ),
                flush=True,
            )
            env.close()

        iteration_dir = args.output / f"iteration_{iteration:02d}"
        metrics = train(
            combined,
            iteration_dir,
            args.epochs,
            256,
            3e-4,
            args.seed + iteration,
        )
        current = iteration_dir / "best_model.pt"
        stats = NormalizationStats.load(iteration_dir / "normalization.json")
        history.append(
            {
                "iteration": iteration,
                "beta": beta,
                "episodes": len(episode_rows),
                "success_rate_percent": 100.0
                * sum(row["success"] for row in episode_rows)
                / len(episode_rows),
                **metrics,
            }
        )
        (args.output / "history.json").write_text(
            json.dumps(history, indent=2), encoding="utf-8"
        )

    shutil.copy2(current, args.output / "final_model.pt")
    shutil.copy2(
        current.with_name("normalization.json"), args.output / "normalization.json"
    )


if __name__ == "__main__":
    main()
