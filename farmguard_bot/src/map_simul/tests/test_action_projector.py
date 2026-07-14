from pathlib import Path
import numpy as np
from learning.envs import LearningHerdingEnv

def test_projector_exact_spacing_and_free_targets():
    env=LearningHerdingEnv(Path("clean_map_horizontal_center_exit.pgm"),"normal",3);env.reset(seed=3);sim=env.simulation;r=env.projector.project(np.array([1,1,1]),sim.hunter_positions,sim.hunter_yaws,sim.animal_position);assert abs(np.linalg.norm(r.hunter2_target-r.hunter1_target)-1.2)<1e-6;assert r.path_found;env.close()
