from pathlib import Path

from learning.envs import LearningHerdingEnv

def test_ten_episode_smoke():
    env=LearningHerdingEnv(Path("clean_map_horizontal_center_exit.pgm"),"mixed",99)
    for episode in range(10):
        obs,_=env.reset(seed=99+episode);done=False;steps=0
        while not done:
            obs,_,terminated,truncated,info=env.step(env.action_space.sample());done=terminated or truncated;steps+=1;assert steps<=int(env.config.corner_episode_time_s/env.config.dt);assert info["formation_spacing_error"]<1e-5
    env.close()
