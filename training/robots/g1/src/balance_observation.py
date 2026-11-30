"""Optional proprioceptive link-origin COM proxy. No global velocity or contact truth.

Relative world velocity is expressed in pelvis coordinates, NOT the derivative
of rotating-frame position. Matches the algebra in DDC Eq4; local task adaptation.
"""
import torch

def balance_state(env):
    from isaaclab.utils.math import quat_apply,quat_rotate_inverse
    robot=env.scene['robot'];data=robot.data
    if not hasattr(env,'_n11_balance_obs'):
        masses=data.default_mass.to(env.device)
        env._n11_balance_obs={'weights':masses/masses.sum(-1,keepdim=True),'feet':[robot.body_names.index(s+'_ankle_roll_link')for s in ['left','right']]}
    cache=env._n11_balance_obs;w=cache['weights'];ids=cache['feet']
    # Startup COM randomization can follow ObservationManager shape discovery.
    # Delay caching until a real post-startup control step has occurred.
    if 'offset'not in cache or getattr(env,'common_step_counter',0)==0:
        offset=data.com_pos_b.clone()
        if getattr(env,'common_step_counter',0)>0:cache['offset']=offset
    else:offset=cache['offset']
    q=data.body_quat_w;pos=data.body_pos_w
    world_offset=quat_apply(q.reshape(-1,4),offset.reshape(-1,3)).reshape_as(pos)
    origin_velocity=data.body_lin_vel_w-torch.cross(data.body_ang_vel_w,world_offset,dim=-1)
    proxy=(pos*w[:,:,None]).sum(1);proxy_velocity=(origin_velocity*w[:,:,None]).sum(1)
    foot=pos[:,ids];foot_vel=origin_velocity[:,ids]
    # Lowest foot from kinematics + gravity; blend both within2cm. No force sensor.
    lower=foot[...,2].min(-1,keepdim=True).values
    support=(foot[...,2]<=lower+.02).to(pos.dtype);support/=support.sum(-1,keepdim=True)
    center=(foot*support[...,None]).sum(1);center_vel=(foot_vel*support[...,None]).sum(1)
    r=quat_rotate_inverse(data.root_quat_w,proxy-center)
    v=quat_rotate_inverse(data.root_quat_w,proxy_velocity-center_vel)
    # Fixed physical scales; original empirical normalizer is already frozen.
    return torch.cat([r[:,:2]/.2,v[:,:2]/.5],-1).clamp(-10,10)

def install(cfg):
    from isaaclab.managers import ObservationTermCfg
    from isaaclab.utils.noise import AdditiveUniformNoiseCfg
    cfg.observations.policy.balance_state=ObservationTermCfg(func=balance_state,noise=AdditiveUniformNoiseCfg(n_min=-.05,n_max=.05))
