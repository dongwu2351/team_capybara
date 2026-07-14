from pathlib import Path
import numpy as np
from learning.envs import LearningHerdingEnv

def test_observation_shape_and_finite():
    env=LearningHerdingEnv(Path("clean_map_horizontal_center_exit.pgm"),"normal",123)
    obs,_=env.reset(seed=123);assert obs.shape==(env.config.observation_dim,);assert np.isfinite(obs).all();env.close()
