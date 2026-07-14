from __future__ import annotations

from pathlib import Path
import argparse,json,importlib.util,shutil
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList,CheckpointCallback
from stable_baselines3.common.vec_env import SubprocVecEnv

from learning.envs import LearningHerdingEnv
from learning.config import LearningConfig
from learning.models import load_policy
from learning.normalization import NormalizationStats
from learning.ppo_validation import DeterministicValidationCallback


def make_env(map_path:Path,seed:int,stats:NormalizationStats):
    def factory(): return LearningHerdingEnv(map_path,"mixed",seed,stats)
    return factory


def initialize_from_bc(model:PPO,bc_path:Path)->dict:
    bc=load_policy(bc_path,"cpu");source=[m for m in bc.network if isinstance(m,torch.nn.Linear)];target=[m for m in model.policy.mlp_extractor.policy_net if isinstance(m,torch.nn.Linear)]+[model.policy.action_net];copied=0
    with torch.no_grad():
        for src,dst in zip(source,target):
            if src.weight.shape==dst.weight.shape: dst.weight.copy_(src.weight);dst.bias.copy_(src.bias);copied+=1
    return {"copied_linear_layers":copied}


def main():
    p=argparse.ArgumentParser();p.add_argument("--initial-model",type=Path,required=True);p.add_argument("--map",type=Path,default=Path("clean_map_horizontal_center_exit.pgm"));p.add_argument("--output",type=Path,default=Path("models/ppo"));p.add_argument("--total-timesteps",type=int,default=2000000);p.add_argument("--n-envs",type=int,default=8);p.add_argument("--seed",type=int,default=20260710);p.add_argument("--eval-frequency",type=int,default=50000);p.add_argument("--eval-episodes",type=int,default=100);p.add_argument("--eval-seed",type=int,default=30260710);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    stats=NormalizationStats.load(a.initial_model.with_name("normalization.json"));
    if stats.mean.shape != (LearningConfig().observation_dim,): raise ValueError("initial model is not a fresh 70 cm-corner model")
    shutil.copy2(a.initial_model.with_name("normalization.json"),a.output/"normalization.json");env=SubprocVecEnv([make_env(a.map,a.seed+i*10000,stats) for i in range(a.n_envs)])
    tensorboard=str(a.output/"tensorboard") if importlib.util.find_spec("tensorboard") else None
    model=PPO("MlpPolicy",env,learning_rate=3e-4,n_steps=1024,batch_size=256,n_epochs=10,gamma=.995,gae_lambda=.95,clip_range=.2,ent_coef=.005,vf_coef=.5,policy_kwargs={"net_arch":{"pi":[128,128,64],"vf":[128,128,64]}},seed=a.seed,verbose=1,tensorboard_log=tensorboard,device="cpu");mapping=initialize_from_bc(model,a.initial_model);config=LearningConfig();mapping["spacing_control"]={"target_m":config.hunter_spacing_m,"tolerance_m":config.spacing_tolerance_m,"accuracy_reward_per_second":config.spacing_accuracy_reward_per_second,"accuracy_reward":"reward_per_second * dt * max(0, 1 - spacing_error / tolerance)"};(a.output/"initialization.json").write_text(json.dumps(mapping,indent=2),encoding="utf-8")
    checkpoint=CheckpointCallback(save_freq=max(1,50000//a.n_envs),save_path=str(a.output/"checkpoints"),name_prefix="ppo");validation=DeterministicValidationCallback(a.map,stats,a.output,a.eval_frequency,a.eval_episodes,a.eval_seed);model.learn(a.total_timesteps,callback=CallbackList([checkpoint,validation]));model.save(a.output/"last_model");env.close()
if __name__=="__main__":main()
