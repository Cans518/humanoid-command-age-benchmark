"""Conservative quality terms; no reference or dynamics changes."""
import torch
from quality_helpers import elbow_position,standing_knee,standing_height,wrist_dense
from quality_helpers import hand_position_dense

def outer_mask(env):
 c=env.command_manager.get_term('motion');t=c.time_steps.float()/50
 return torch.maximum(((118.-t)/3).clamp(0,1),((t-135.)/3).clamp(0,1))
def upper_position(env):return hand_position_dense(env,.15)*outer_mask(env)
def upper_orientation(env):return wrist_dense(env,.80)*outer_mask(env)
def elbows(env):return elbow_position(env,.15)*outer_mask(env)
def install(cfg):
 from isaaclab.managers import RewardTermCfg as Term
 # T29 precision_landmarks remains intact. New upper terms blend off115-118/on135-138.
 cfg.rewards.a3_quality_hand_position=Term(func=upper_position,weight=1.,params={})
 cfg.rewards.a3_quality_wrist_dense=Term(func=upper_orientation,weight=.5,params={})
 cfg.rewards.a3_quality_elbows=Term(func=elbows,weight=1.,params={})
 cfg.rewards.a3_quality_standing_knee=Term(func=standing_knee,weight=1.5,params={'std':.12})
 cfg.rewards.a3_quality_standing_height=Term(func=standing_height,weight=.5,params={'std':.04})
