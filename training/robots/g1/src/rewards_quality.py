"""Prepared quality objectives, inactive unless explicitly registered in a stage.

Upper pose uses the same exponential joint error form already used by this
project's leg controller, restricted to shoulders/elbows. It does not constrain
leg pose or mix a second policy into the control output.
"""
import torch

def upper_pose(env,command_name,std=.30,core_weight=0.):
 cmd=env.command_manager.get_term(command_name);robot=env.scene['robot']
 if not hasattr(env,'_n13_upper_joint_ids'):
  env._n13_upper_joint_ids=[i for i,n in enumerate(robot.joint_names)if 'shoulder'in n or 'elbow'in n]
  assert len(env._n13_upper_joint_ids)==8
 ids=env._n13_upper_joint_ids
 mse=(robot.data.joint_pos[:,ids]-cmd.joint_pos[:,ids]).square().mean(-1)
 ordinary=(cmd.time_steps<5750)|(cmd.time_steps>6600)
 return torch.exp(-mse/std**2)*(ordinary.float()+(~ordinary).float()*core_weight)

def landing_pelvis_velocity(env,command_name,scale=.15):
 cmd=env.command_manager.get_term(command_name);i=cmd.cfg.body_names.index('pelvis')
 error=(cmd.robot_body_lin_vel_w[:,i,:2]-cmd.body_lin_vel_w[:,i,:2])/scale
 cost=(torch.sqrt(1+error.square().sum(-1))-1).clamp(max=5.)
 u=((cmd.time_steps.float()-6425.)/25.).clamp(0,1)
 return cost*u.square()*(3-2*u)*(cmd.time_steps<=6600)

def install(cfg,profile):
 from isaaclab.managers import RewardTermCfg
 if profile=='upper-pose':
  cfg.rewards.motion_upper_pose=RewardTermCfg(func=upper_pose,weight=1.,params={'command_name':'motion','std':.30})
 elif profile=='core-upper-pose':
  cfg.rewards.motion_upper_pose.params['core_weight']=.5
 elif profile=='core-upper-light':
  cfg.rewards.motion_upper_pose.params['core_weight']=.15
 elif profile=='long-rollout':cfg.episode_length_s=20.
 elif profile=='steady-support':cfg.rewards.motion_support_tilt_rate.weight=-.75
 elif profile=='steady-support-mild':cfg.rewards.motion_support_tilt_rate.weight=-.65
 elif profile=='landing-recovery':
  cfg.rewards.motion_landing_pelvis_velocity=RewardTermCfg(func=landing_pelvis_velocity,weight=-.75,params={'command_name':'motion','scale':.15})
 elif profile!='none':raise ValueError(profile)
