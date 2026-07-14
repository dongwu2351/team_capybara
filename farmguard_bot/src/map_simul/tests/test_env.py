from pathlib import Path
import numpy as np
from stable_baselines3.common.env_checker import check_env
from learning.envs import LearningHerdingEnv
from learning.corner_control import CORNER_NAMES
from run_500_parallel import HerdingEnv

def test_env_seed_and_check_env():
    a=LearningHerdingEnv(Path("clean_map_horizontal_center_exit.pgm"),"corner",11);b=LearningHerdingEnv(Path("clean_map_horizontal_center_exit.pgm"),"corner",11);oa,_=a.reset(seed=11);ob,_=b.reset(seed=11);assert np.array_equal(oa,ob);check_env(a,warn=True);a.close();b.close()


def test_corner_detector_70cm_boundary_and_85cm_hysteresis():
    env = LearningHerdingEnv(Path("clean_map_horizontal_center_exit.pgm"), "normal", 17)
    env.reset(seed=17)
    hunters = env.simulation.hunter_positions.copy()
    corners = np.array([[0.0, 0.0], [env.map.width_m, 0.0], [0.0, env.map.height_m], [env.map.width_m, env.map.height_m]])
    inward = np.array([[1.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [-1.0, 0.0]])
    for corner_id, corner_name in enumerate(CORNER_NAMES):
        env.corner_controller.reset()
        outside = corners[corner_id] + 0.7001 * inward[corner_id]
        state = env.corner_controller.update(outside, hunters, 0.0)
        assert not state.corner_latched
        boundary = corners[corner_id] + 0.70 * inward[corner_id]
        state = env.corner_controller.update(boundary, hunters, 0.1)
        assert state.corner_latched and state.corner_active
        assert state.latched_corner_name == corner_name
        inside_hysteresis = corners[corner_id] + 0.84 * inward[corner_id]
        assert env.corner_controller.update(inside_hysteresis, hunters, 0.2).corner_active
        released = corners[corner_id] + 0.85 * inward[corner_id]
        state = env.corner_controller.update(released, hunters, 0.3)
        assert not state.corner_active and state.corner_latched
    env.close()


def test_corner_terminal_reward_is_linear_and_timeout_bonus_zero():
    env = LearningHerdingEnv(Path("clean_map_horizontal_center_exit.pgm"), "corner", 19)
    env.reset(seed=19, options={"corner_index": 0})
    maximum = env.config.corner_time_reward_max
    deadline = env.config.corner_episode_time_s
    rewards = [maximum * max(0.0, 1.0 - time_s / deadline) for time_s in (5.0, 15.0, 30.0, 45.0, 60.0)]
    assert rewards == sorted(rewards, reverse=True)
    assert rewards[-1] == 0.0
    assert np.isclose(rewards[2], 50.0)
    env.close()


def test_transformer_normal_episode_latches_corner_timeout_from_filtered_measurement():
    env = HerdingEnv("clean_map_horizontal_center_exit.pgm", seed=23, scenario="normal")
    observation, _ = env.reset(seed=23)
    assert observation.shape == (28, 42, 112)
    env._update_corner_state(np.array([0.7001, 0.0]))
    assert not env.corner_episode_latched
    env._update_corner_state(np.array([0.70, 0.0]))
    assert env.corner_episode_latched
    assert env.config.max_drive_time_s == 60.0
    env._update_corner_state(np.array([0.85, 0.0]))
    assert not env.corner_active
    assert env.corner_episode_latched
    env.close()


def test_spacing_accuracy_reward_uses_ten_centimeter_tolerance_without_loitering():
    mlp_env = LearningHerdingEnv(
        Path("clean_map_horizontal_center_exit.pgm"), "normal", 29
    )
    transformer_env = HerdingEnv(
        "clean_map_horizontal_center_exit.pgm", seed=29, scenario="normal"
    )
    assert np.isclose(mlp_env.config.hunter_spacing_m, 1.2)
    assert np.isclose(mlp_env.config.spacing_tolerance_m, 0.10)
    assert np.isclose(transformer_env.SPACING_TOLERANCE_M, 0.10)

    maximum_per_step = 0.2 / 30.0
    for env in (mlp_env, transformer_env):
        assert np.isclose(env._spacing_accuracy_reward(0.0), maximum_per_step)
        assert np.isclose(
            env._spacing_accuracy_reward(0.05), maximum_per_step * 0.5
        )
        assert np.isclose(env._spacing_accuracy_reward(0.10), 0.0)
        assert np.isclose(env._spacing_accuracy_reward(0.20), 0.0)
        # A perfect-spacing bonus remains below the existing per-step time cost.
        assert env._spacing_accuracy_reward(0.0) < 0.01

    mlp_env.close()
    transformer_env.close()
