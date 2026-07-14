from __future__ import annotations

from pathlib import Path
import argparse
import json
import time
import numpy as np

from learning.data.dataset_writer import write_episode, write_metadata
from learning.envs import LearningHerdingEnv


def collect_scenario(
    map_path: Path, output: Path, scenario: str, episodes: int,
    seed: int, start_id: int = 0,
) -> list[dict]:
    env = LearningHerdingEnv(map_path, scenario=scenario, seed=seed)
    summaries = []
    for local_id in range(episodes):
        episode_id = start_id + local_id
        _, reset_info = env.reset(seed=seed + local_id)
        observations, actions, phases = [], [], []
        terminated = truncated = False
        info = {"termination_reason": "running", "success": False}
        while not (terminated or truncated):
            expert_action, teaching_phase = env.teaching_action()
            observations.append(env._raw_observation())
            actions.append(expert_action)
            phases.append(teaching_phase)
            _, _, terminated, truncated, info = env.step(expert_action)
        metadata = {
            **reset_info, "seed": seed + local_id, "dt": env.config.dt,
            "initial_heading_offset_deg": float(env.simulation.initial_heading_offset_deg),
            "corner_latched": bool(info["corner_latched"]),
            "corner_detection_time_s": info["corner_detection_time_s"],
            "opening_hunter_id": info["opening_hunter_id"],
            "opening_duration_s": info["opening_duration_s"],
            "opening_retry_count": info["opening_retry_count"],
            "opening_success": bool(info["opening_success"]),
            "corner_time_reward": float(info["corner_time_reward"]),
            "spacing_tolerance_m": float(info["spacing_tolerance_m"]),
            "spacing_within_tolerance_rate_percent": float(
                info["spacing_within_tolerance_rate_percent"]
            ),
            "spacing_accuracy_reward_mean": float(
                info["spacing_accuracy_reward_mean"]
            ),
        }
        write_episode(
            output, episode_id, np.asarray(observations), np.asarray(actions),
            np.asarray(phases), bool(info["success"]), str(info["termination_reason"]), metadata,
        )
        summary = {"episode_id": episode_id, "seed": seed + local_id, **info}
        summaries.append(summary)
        print(json.dumps({"collection_progress": summary}, default=float), flush=True)
    env.close()
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", type=Path, default=Path("clean_map_horizontal_center_exit.pgm"))
    parser.add_argument("--output", type=Path, default=Path("datasets/expert"))
    parser.add_argument("--normal-episodes", type=int, default=2000)
    parser.add_argument("--corner-episodes", type=int, default=2000)
    parser.add_argument(
        "--preflight-traces",
        type=Path,
        help=(
            "Passed corner preflight successful_traces directory. Its sibling "
            "PRECHECK_PASSED is mandatory; traces are renumbered after normal episodes."
        ),
    )
    parser.add_argument("--seed", type=int, default=20260710)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.glob("episode_*.npz")):
        raise FileExistsError(
            f"{args.output} already contains episodes; use a fresh dataset directory"
        )
    preflight_sources: list[Path] | None = None
    if args.preflight_traces is not None:
        if args.corner_episodes != 0:
            raise ValueError(
                "set --corner-episodes 0 when --preflight-traces is provided"
            )
        marker = args.preflight_traces.parent / "PRECHECK_PASSED"
        if not marker.is_file():
            raise FileNotFoundError(
                f"corner preflight gate marker not found: {marker}"
            )
        marker_data = json.loads(marker.read_text(encoding="utf-8"))
        preflight_sources = sorted(args.preflight_traces.glob("episode_*.npz"))
        expected = int(marker_data["successful_traces"])
        if expected < 95 or len(preflight_sources) != expected:
            raise ValueError(
                f"preflight trace count mismatch: marker={expected}, files={len(preflight_sources)}"
            )
    start = time.perf_counter()
    normal = collect_scenario(args.map, args.output, "normal", args.normal_episodes, args.seed)
    if preflight_sources is not None:
        corner = []
        for trace_index, source in enumerate(preflight_sources):
            with np.load(source, allow_pickle=False) as data:
                metadata = json.loads(str(data["metadata_json"].item()))
                episode_id = len(normal) + trace_index
                write_episode(
                    args.output,
                    episode_id,
                    data["observations"],
                    data["actions"],
                    data["phases"],
                    bool(data["success"]),
                    str(data["termination_reason"].item()),
                    {
                        **metadata,
                        "source_episode_file": source.name,
                        "source_preflight": str(args.preflight_traces.parent),
                        "merged_episode_id": episode_id,
                    },
                )
                corner.append(
                    {
                        "episode_id": episode_id,
                        "success": bool(data["success"]),
                        "termination_reason": str(data["termination_reason"].item()),
                        "corner": metadata.get("corner"),
                    }
                )
    else:
        corner = collect_scenario(
            args.map,
            args.output,
            "corner",
            args.corner_episodes,
            args.seed + 1_000_000,
            len(normal),
        )
    all_rows = normal + corner
    write_metadata(args.output, {
        "seed": args.seed, "normal_episodes": len(normal), "corner_episodes": len(corner),
        "preflight_traces": str(args.preflight_traces) if args.preflight_traces else None,
        "successes": sum(bool(row["success"]) for row in all_rows),
        "runtime_s": time.perf_counter() - start,
    })
    print(f"Collected {len(all_rows)} episodes in {time.perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()
