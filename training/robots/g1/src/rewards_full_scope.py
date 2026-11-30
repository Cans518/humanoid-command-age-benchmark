"""Optional reward scope integration: N06 outside115-132, N11 inside.

Training rewards only; no policy selection, action mixing or physical assists.
Prepared after A125 evidence; initially unused, must opt in explicitly.
"""
import torch

def phase(env,command_name='motion'):
 f=env.command_manager.get_term(command_name).time_steps
 return (f>=5750)&(f<=6600)

def linear_velocity(env,command_name,body_names):
 from whole_body_tracking.tasks.tracking import mdp
 old=mdp.motion_global_body_linear_velocity_error_exp(env,command_name,std=.25,body_names=body_names)
 single=mdp.motion_global_body_linear_velocity_error_exp(env,command_name,std=.6,body_names=body_names)
 return torch.where(phase(env,command_name),single,old)

def angular_velocity(env,command_name,body_names):
 from whole_body_tracking.tasks.tracking import mdp
 old=mdp.motion_global_body_angular_velocity_error_exp(env,command_name,std=.4,body_names=body_names)
 single=mdp.motion_global_body_angular_velocity_error_exp(env,command_name,std=1.2,body_names=body_names)
 return torch.where(phase(env,command_name),single,old)

def action_rate(env):
 from isaaclab.envs.mdp import action_rate_l2
 return action_rate_l2(env)*torch.where(phase(env),.3,.1)

def support_huber(env,command_name,scale):
 from rewards_stability import support_huber_penalty
 return support_huber_penalty(env,command_name,scale)*phase(env,command_name)

def support_angular(env,command_name,scale):
 from rewards_stability import support_angular_huber_penalty
 return support_angular_huber_penalty(env,command_name,scale)*phase(env,command_name)

def force_change(env,command_name,scale_bodyweight):
 from rewards_stability import single_force_change_penalty
 return single_force_change_penalty(env,command_name,scale_bodyweight)*phase(env,command_name)

def install(cfg):
 # The tilt reward and all original tracking terms already match both parents.
 cfg.rewards.motion_balance_linear_velocity.func=linear_velocity
 cfg.rewards.motion_balance_linear_velocity.params={'command_name':'motion','body_names':['pelvis','torso_link']}
 cfg.rewards.motion_balance_angular_velocity.func=angular_velocity
 cfg.rewards.motion_balance_angular_velocity.params={'command_name':'motion','body_names':['pelvis','torso_link']}
 cfg.rewards.action_rate_l2.func=action_rate;cfg.rewards.action_rate_l2.weight=-1.
 cfg.rewards.motion_support_huber.func=support_huber
 cfg.rewards.motion_support_angular_huber.func=support_angular
 cfg.rewards.motion_single_force_change.func=force_change
