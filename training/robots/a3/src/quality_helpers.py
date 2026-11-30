"""最终 A3 奖励使用的几何和站立区间计算。角度为弧度，位置为米。"""
import torch

def huber(x):return torch.where(x<=1,.5*x.square(),x-.5)

def wrist_dense(env,scale=.6):
 from isaaclab.utils.math import quat_error_magnitude
 c=env.command_manager.get_term('motion');ids=[c.cfg.body_names.index(s+'_wrist_yaw_Link')for s in ['left','right']]
 # Average per-wrist smooth Huber angular cost retains a signal above exponential saturation.
 e=quat_error_magnitude(c.body_quat_relative_w[:,ids],c.robot_body_quat_w[:,ids])/scale
 return 1.-huber(e).mean(-1)

def elbow_position(env,std=.12):
 c=env.command_manager.get_term('motion');ids=[c.cfg.body_names.index(s+'_elbow_Link')for s in ['left','right']]
 e=(c.robot_body_pos_w[:,ids]-c.body_pos_relative_w[:,ids]).square().sum(-1)
 return torch.exp(-e/(std*std)).mean(-1)

def standing_data(env):
 c=env.command_manager.get_term('motion')
 if not hasattr(c,'_quality_sole'):
  import numpy as np
  from pathlib import Path
  c._quality_sole=torch.as_tensor(np.load(Path(c.cfg.motion_file).with_suffix('.sole.npy')),device=c.device,dtype=torch.float)
  c._quality_knees=[c.robot.joint_names.index(s+'_knee_joint')for s in ['left','right']];c._quality_feet=[c.cfg.body_names.index(s+'_ankle_roll_Link')for s in ['left','right']]
 k=c._quality_knees;mask=(c._quality_sole[c.time_steps].max(-1).values<.025)&(c.body_lin_vel_w[:,c._quality_feet].norm(dim=-1).max(-1).values<.20)&(c.joint_pos[:,k].max(-1).values<35*torch.pi/180)
 return c,k,mask

def standing_knee(env,std=.12):
 c,k,mask=standing_data(env);e=(c.robot_joint_pos[:,k]-c.joint_pos[:,k]).square();return torch.exp(-e/(std*std)).mean(-1)*mask

def standing_height(env,std=.035):
 c,k,mask=standing_data(env);i=c.cfg.body_names.index('pelvis_link');e=c.robot_body_pos_w[:,i,2]-c.body_pos_w[:,i,2];return torch.exp(-e.square()/(std*std))*mask

def hand_position_dense(env,scale=.12):
 c=env.command_manager.get_term('motion');ids=[c.cfg.body_names.index(s+'_wrist_yaw_Link')for s in ['left','right']]
 e=(c.robot_body_pos_w[:,ids]-c.body_pos_relative_w[:,ids]).norm(dim=-1)/scale
 return 1.-huber(e).mean(-1)
