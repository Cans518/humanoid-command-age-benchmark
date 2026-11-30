"""N11 phase-specific objectives. No forces, contact gating, or reference edits."""
import numpy as np
import torch
from rewards_continuous import _tables

def tilt_cost(gravity_body,reference_gravity,scale=.06):
    return (torch.sqrt(1+((gravity_body-reference_gravity)[...,:2]/scale).square().sum(-1))-1).clamp(max=5.)

def support_tilt_penalty(env,command_name):
    from isaaclab.utils.math import quat_rotate_inverse
    cmd,t=_tables(env,command_name);ids=t['robot_foot_ids']
    if 'smooth_stance'not in t:
        mask=t['stance'].float().cpu().numpy();padded=np.pad(mask,((2,2),(0,0)),mode='edge')
        smooth=np.stack([np.convolve(padded[:,k],np.ones(5)/5,mode='valid')for k in range(2)],-1)
        t['smooth_stance']=torch.tensor(smooth,dtype=torch.float32,device=env.device)
        t['reference_foot_ids']=[cmd.cfg.body_names.index(side+'_ankle_roll_link')for side in ['left','right']]
    aq=cmd.robot.data.body_quat_w[:,ids];rq=cmd.body_quat_w[:,t['reference_foot_ids']]
    down=aq.new_tensor([0.,0.,-1.]).expand(len(aq)*2,-1)
    gravity=quat_rotate_inverse(aq.reshape(-1,4),down).reshape(-1,2,3)
    target=quat_rotate_inverse(rq.reshape(-1,4),down).reshape(-1,2,3)
    return (tilt_cost(gravity,target)*t['smooth_stance'][cmd.time_steps]).sum(-1)

def support_center_penalty(env,command_name):
    from isaaclab.utils.math import quat_apply,quat_rotate_inverse,yaw_quat
    cmd,t=_tables(env,command_name);r=cmd.robot;ids=t['robot_foot_ids'];w=t['mass_weights']
    c=(r.data.body_com_pos_w*w[:,:,None]).sum(1);v=(r.data.body_lin_vel_w*w[:,:,None]).sum(1)
    q=r.data.body_quat_w[:,ids];p=r.data.body_pos_w[:,ids];o=r.data.body_ang_vel_w[:,ids]
    offset=quat_apply(q.reshape(-1,4),r.data.com_pos_b[:,ids].reshape(-1,3)).reshape(-1,2,3)
    vp=r.data.body_lin_vel_w[:,ids]-torch.cross(o,offset,dim=-1)
    rel=c[:,None]-p;vel=v[:,None]-vp
    xi=rel[...,:2]+vel[...,:2]*torch.sqrt(rel[...,2].clamp(.25,1.2)/9.81)[...,None]
    vec=torch.cat([xi,torch.zeros_like(xi[...,:1])],-1)
    xy=quat_rotate_inverse(yaw_quat(q.reshape(-1,4)),vec.reshape(-1,3)).reshape(-1,2,3)[...,:2]
    # Interior dead band; does not demand exact COM/reference joint equality.
    deviation=torch.relu((xy-xy.new_tensor([.04,0.])).abs()-xy.new_tensor([.04,.012]))
    cost=(torch.sqrt(1+(deviation/xy.new_tensor([.04,.025])).square().sum(-1))-1).clamp(max=5.)
    return (cost*t['stance'][cmd.time_steps]).sum(-1)

def swing_height_penalty(env,command_name,scale=.08,tolerance=.04):
    cmd,t=_tables(env,command_name);ids=t['robot_foot_ids']
    if 'reference_foot_ids'not in t:
        t['reference_foot_ids']=[cmd.cfg.body_names.index(side+'_ankle_roll_link')for side in ['left','right']]
    actual=cmd.robot.data.body_pos_w[:,ids,2]
    target=cmd.body_pos_w[:,t['reference_foot_ids'],2]
    error=torch.relu((actual-target).abs()-tolerance)/scale
    cost=(torch.sqrt(1+error.square())-1).clamp(max=5.)
    swing=(1-t['planned'][cmd.time_steps])*t['high'][cmd.time_steps,None]
    return (cost*swing).sum(-1)

def support_tilt_rate_penalty(env,command_name,scale=.5):
    # Derivative of foot-plane gravity tilt: horizontal world angular velocity.
    # Reference-only phase mask; no measured-force/actual-lift gating.
    cmd,t=_tables(env,command_name)
    if 'smooth_stance'not in t:support_tilt_penalty(env,command_name)
    actual=cmd.robot.data.body_ang_vel_w[:,t['robot_foot_ids'],:2]
    target=cmd.body_ang_vel_w[:,t['reference_foot_ids'],:2]
    cost=(torch.sqrt(1+((actual-target)/scale).square().sum(-1))-1).clamp(max=5.)
    return (cost*t['smooth_stance'][cmd.time_steps]).sum(-1)

def landing_torso_rate_penalty(env,command_name,scale=.25):
    cmd=env.command_manager.get_term(command_name)
    torso=cmd.cfg.body_names.index('torso_link')
    error=(cmd.robot_body_ang_vel_w[:,torso,:2]-cmd.body_ang_vel_w[:,torso,:2])/scale
    cost=(torch.sqrt(1+error.square().sum(-1))-1).clamp(max=5.)
    # Full motion: preserve smooth onset128.5--129.0 and stop after132s.
    u=((cmd.time_steps.float()-6425.)/25.).clamp(0,1)
    return cost*u.square()*(3-2*u)*(cmd.time_steps<=6600)

def install(cfg,profile):
    from isaaclab.managers import RewardTermCfg
    if profile in ['transition-support','transition-flat']:
        cfg.n11_contact_full_single_phase=True
        if profile=='transition-support':return
    if profile=='height-recovery':
        cfg.rewards.motion_swing_height=RewardTermCfg(func=swing_height_penalty,weight=-1.,params={'command_name':'motion','scale':.08,'tolerance':.04})
        return
    cfg.rewards.motion_support_tilt=RewardTermCfg(func=support_tilt_penalty,weight=-1.,params={'command_name':'motion'})
    if profile in ['damped-center','damped-center-height','damped-center-rate','damped-center-rate-height','balanced-landing']:
        cfg.rewards.motion_support_center=RewardTermCfg(func=support_center_penalty,weight=-1.,params={'command_name':'motion'})
    if profile in ['damped-center-height','damped-center-rate-height','balanced-landing']:
        cfg.rewards.motion_swing_height=RewardTermCfg(func=swing_height_penalty,weight=-1.,params={'command_name':'motion','scale':.08,'tolerance':.04})
    if profile in ['damped-center-rate','damped-center-rate-height','balanced-landing']:
        cfg.rewards.motion_support_tilt_rate=RewardTermCfg(func=support_tilt_rate_penalty,weight=-.5,params={'command_name':'motion','scale':.5})
    if profile=='balanced-landing':
        cfg.rewards.motion_landing_torso_rate=RewardTermCfg(func=landing_torso_rate_penalty,weight=-1.,params={'command_name':'motion','scale':.25})
