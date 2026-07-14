import torch
from learning.models import HerdingMLPPolicy

def test_policy_shape_range_and_roundtrip(tmp_path):
    model=HerdingMLPPolicy(32);x=torch.zeros(4,32);y=model(x);assert y.shape==(4,3);assert torch.max(torch.abs(y))<=1
    path=tmp_path/"model.pt";torch.save({"model_state":model.state_dict(),"observation_dim":32},path);from learning.models import load_policy;loaded=load_policy(path);assert torch.allclose(model(x),loaded(x))
