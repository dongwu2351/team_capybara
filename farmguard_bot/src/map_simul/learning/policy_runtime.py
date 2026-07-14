from __future__ import annotations

from pathlib import Path
import time
import numpy as np
import torch

from herding_control import HerdingSupervisor, OccupancyMap, Point2D, Pose2D
from herding_control.types import HunterOrder, PairOrder
from learning.config import LearningConfig
from learning.corner_control import CornerOpeningController
from learning.features import build_observation
from learning.models import load_policy
from learning.normalization import NormalizationStats
from learning.safety import ActionProjector


class LearnedHerdingController:
    def __init__(self, model_path: Path, occupancy_map: OccupancyMap, controller_config,
                 fallback_supervisor: HerdingSupervisor) -> None:
        self.config = LearningConfig()
        self.map = occupancy_map; self.supervisor = fallback_supervisor
        self.device = torch.device("cpu")
        self.model = load_policy(Path(model_path), self.device)
        self.normalization = NormalizationStats.load(Path(model_path).with_name("normalization.json"))
        self.projector = ActionProjector(occupancy_map, fallback_supervisor, self.config)
        self.corner_controller = CornerOpeningController(occupancy_map, self.config)
        self.episode_elapsed_s = 0.0

    def reset_episode(self) -> None:
        self.corner_controller.reset()
        self.episode_elapsed_s = 0.0

    def plan_pair_orders(self, hunter_poses, animal_position, animal_velocity, phase="active"):
        start = time.perf_counter()
        positions = np.array([[p.x,p.y] for p in hunter_poses]); yaws=np.array([p.yaw for p in hunter_poses])
        animal=np.array([animal_position.x,animal_position.y]); velocity=np.asarray(animal_velocity)
        corner = self.corner_controller.update(
            animal, positions, self.episode_elapsed_s
        )
        obs=build_observation(
            self.map,self.supervisor,positions,yaws,animal,velocity,phase,True,self.config,
            nearest_corner_distance=corner.nearest_corner_distance_m,
            corner_active=corner.corner_active,
            opening_phase=corner.opening_phase,
            opening_hunter_id=corner.opening_hunter_id,
        )
        if self.normalization.mean.shape != obs.shape:
            raise ValueError(
                "Model observation dimension is stale; train a fresh 70 cm-corner model"
            )
        with torch.no_grad(): action=self.model(torch.from_numpy(self.normalization.normalize(obs)).to(self.device).unsqueeze(0)).cpu().numpy()[0]
        action, opening_override = self.corner_controller.priority_action(action, positions)
        result=self.projector.project(action,positions,yaws,animal)
        if result.fallback_used:
            pair=self.supervisor.plan_pair_orders(hunter_poses,animal_position,phase)
        else:
            targets=(result.hunter1_target,result.hunter2_target); orders=[]
            for i,target in enumerate(targets):
                goal=Point2D(float(target[0]),float(target[1])); yaw=float(np.arctan2(animal[1]-target[1],animal[0]-target[0]))
                orders.append(HunterOrder(i,Pose2D(goal.x,goal.y,yaw),goal,[goal],phase,self.supervisor.exit_position,Point2D(*targets[1-i]),1.2,True,"learned+safety"))
            pair=PairOrder((orders[0],orders[1]),Point2D(*np.mean(targets,axis=0)),0.0,1.2,phase)
        self.episode_elapsed_s += self.config.dt
        return pair,{
            "inference_ms":(time.perf_counter()-start)*1000,
            "fallback_used":result.fallback_used,
            "fallback_reason":result.fallback_reason,
            "corner_active":corner.corner_active,
            "corner_latched":corner.corner_latched,
            "corner":corner.latched_corner_name,
            "opening_override":opening_override,
            "opening_hunter_id":corner.opening_hunter_id,
            "opening_duration_s":self.corner_controller.opening_duration_s,
        }
