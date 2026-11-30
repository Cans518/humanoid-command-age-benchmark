"""Support-relative LIP balance proxy; no claim of full DDC reproduction."""
import torch
from rewards_continuous import _tables,COM_vertical_penalty

def outside_margin_cost(xy,scale=.03):
    """Foot-yaw rectangle, 5mm inset from a generous collision footprint."""
    lower=xy.new_tensor([-.055,-.030]);upper=xy.new_tensor([.135,.030])
    violation=torch.relu(lower-xy)+torch.relu(xy-upper)
    return (torch.sqrt(1+(violation/scale).square().sum(-1))-1).clamp(max=5.)

def support_capture_margin_penalty(env,command_name):
    from isaaclab.utils.math import quat_apply,quat_rotate_inverse,yaw_quat
    cmd,t=_tables(env,command_name);robot=cmd.robot
    if 'robot_foot_ids' not in t:
        t['robot_foot_ids']=[robot.body_names.index(s+'_ankle_roll_link')for s in ['left','right']]
        mass=robot.data.default_mass.to(env.device);t['mass_weights']=mass/mass.sum(-1,keepdim=True)
    ids=t['robot_foot_ids'];w=t['mass_weights']
    com=(robot.data.body_com_pos_w*w[:,:,None]).sum(1)
    velocity=(robot.data.body_lin_vel_w*w[:,:,None]).sum(1)
    foot=robot.data.body_pos_w[:,ids];quat=robot.data.body_quat_w[:,ids]
    omega=robot.data.body_ang_vel_w[:,ids]
    com_offset=quat_apply(quat.reshape(-1,4),robot.data.com_pos_b[:,ids].reshape(-1,3)).reshape(-1,2,3)
    origin_velocity=robot.data.body_lin_vel_w[:,ids]-torch.cross(omega,com_offset,dim=-1)
    relative=com[:,None]-foot;relative_velocity=velocity[:,None]-origin_velocity
    height=relative[:,:,2].clamp(min=.25,max=1.2)
    capture=relative[:,:,:2]+relative_velocity[:,:,:2]*torch.sqrt(height/abs(env.cfg.sim.gravity[2]))[:,:,None]
    vector=torch.cat([capture,torch.zeros_like(capture[:,:,:1])],-1)
    xy=quat_rotate_inverse(yaw_quat(quat.reshape(-1,4)),vector.reshape(-1,3)).reshape(-1,2,3)[:,:,:2]
    return (outside_margin_cost(xy)*t['stance'][cmd.time_steps]).sum(-1)

def install(cfg):
    from isaaclab.managers import RewardTermCfg
    cfg.rewards.motion_capture_margin=RewardTermCfg(func=support_capture_margin_penalty,weight=-1.,params={'command_name':'motion'})
    cfg.rewards.motion_support_COM_vertical=RewardTermCfg(func=COM_vertical_penalty,weight=-.5,params={'command_name':'motion','scale':.15})
