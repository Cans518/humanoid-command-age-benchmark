"""Optional four-channel balance adapter, preserving the original actor matmul."""
import torch
from torch import nn
from torch.nn import functional as F
from rsl_rl.modules import ActorCritic

class BalanceLinear(nn.Module):
    def __init__(self,original):
        super().__init__()
        self.weight=original.weight;self.bias=original.bias
        self.balance_weight=nn.Parameter(torch.zeros(original.out_features,4,device=original.weight.device,dtype=original.weight.dtype))
        self.in_features=original.in_features+4;self.out_features=original.out_features
    def forward(self,x):
        # Keep legacy160 GEMM exactly; zero adapter cannot perturb the parent.
        return F.linear(x[...,:160].contiguous(),self.weight,self.bias)+F.linear(x[...,160:],self.balance_weight,None)

class ActorCriticBalance(ActorCritic):
    def __init__(self,num_actor_obs,num_critic_obs,num_actions,**kwargs):
        assert num_actor_obs==164 and num_critic_obs==286
        super().__init__(160,num_critic_obs,num_actions,**kwargs)
        self.actor[0]=BalanceLinear(self.actor[0])
