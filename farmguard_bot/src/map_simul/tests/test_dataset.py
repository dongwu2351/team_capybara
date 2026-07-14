from pathlib import Path
import numpy as np
from learning.data.dataset_writer import write_episode
from learning.data.dataset_loader import create_episode_split

def test_episode_split_has_no_overlap(tmp_path:Path):
    for i in range(20):write_episode(tmp_path,i,np.zeros((2,32),np.float32),np.zeros((2,3),np.float32),np.array(["active"]*2),True,"success",{})
    split=create_episode_split(tmp_path,tmp_path/"split.json",7);groups=[set(split[k]) for k in ("train","validation","test")];assert not(groups[0]&groups[1] or groups[0]&groups[2] or groups[1]&groups[2])
