from pathlib import Path
import numpy as np
from herding_control import Point2D,Pose2D
from learning.envs import LearningHerdingEnv
from learning.features import pair_order_to_expert_action,wrap_angle

def test_expert_action_range_and_yaw_wrap():
    env=LearningHerdingEnv(Path("clean_map_horizontal_center_exit.pgm"),"normal",1);env.reset(seed=1);sim=env.simulation;poses=tuple(Pose2D(*p,y) for p,y in zip(sim.hunter_positions,sim.hunter_yaws));order=env.supervisor.plan_pair_orders(poses,Point2D(*sim.animal_position),"active",False);action=pair_order_to_expert_action(poses,order,env.config.dt,1.2,.3,.5);assert action.shape==(3,);assert np.max(np.abs(action))<=1;assert -np.pi<=wrap_angle(8.0)<=np.pi;env.close()
