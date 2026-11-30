"""Local contact-aware extension; does not apply forces or alter policy inputs."""
import numpy as np
import torch

def load_band_cost(force_BW, stance):
    """Mean over available physics history. No exact bodyweight target.

    force_BW: N x history x 2; stance: N x 2 reference-only mask.
    Broad [0.5,1.5]BW band allows physical vertical acceleration.
    """
    low=(torch.relu(.5-force_BW)/.5).square()
    high=torch.relu(force_BW-1.5).square()
    return ((low+high).clamp(max=5.)*stance[:,None]).sum(-1).mean(-1)

def _tables(env,command_name):
    cmd=env.command_manager.get_term(command_name)
    if not hasattr(env,'_n10_contact'):
        with np.load(cmd.cfg.motion_file) as z:
            c=z['planned_contact'].astype(bool);cl=z['sole_clearance']
        high=(c.sum(-1)==1)&(cl.max(-1)>.1)&(cl.min(-1)<.008)
        # Keep the accepted local objectives at their absolute motion phase.
        frames=np.arange(len(c));high &= (frames>=5750)&(frames<=6600)
        if getattr(env.cfg,'n11_contact_full_single_phase',False):
            frames=np.arange(len(c))
            # Main single-leg stance: full planned support from123.46 to129.6,
            # including low-lift entry/exit omitted by the >10cm diagnostic mask.
            high=(c.sum(-1)==1)&(cl.min(-1)<.008)&(frames>=400)&(frames<=750)
        env._n10_contact={'stance':torch.tensor(c&high[:,None],device=env.device),
                         'high':torch.tensor(high,device=env.device),
                         'planned':torch.tensor(c,dtype=torch.float32,device=env.device)}
        sensor=env.scene['contact_forces'];robot=cmd.robot
        names=sensor.body_names
        env._n10_contact['sensor_ids']=[names.index(side+'_ankle_roll_link')for side in ['left','right']]
        mass=robot.data.default_mass.to(env.device)
        env._n10_contact['bodyweight']=mass.sum(-1)*abs(env.cfg.sim.gravity[2])
        env._n10_contact['mass_weights']=mass/mass.sum(-1,keepdim=True)
        env._n10_contact['robot_foot_ids']=[robot.body_names.index(side+'_ankle_roll_link')for side in ['left','right']]
    return cmd,env._n10_contact

def continuous_load_penalty(env,command_name):
    cmd,t=_tables(env,command_name);sensor=env.scene['contact_forces']
    ids=t['sensor_ids']
    force=sensor.data.net_forces_w_history[:,:,ids,2].clamp(min=0)
    bw=t['bodyweight']
    cost=load_band_cost(force/bw[:,None,None],t['stance'][cmd.time_steps])
    # Skip reset history, but the policy cannot gate the objective by unloading.
    return torch.where(env.episode_length_buf>1,cost,torch.zeros_like(cost))

def reference_contact_reward(env,command_name):
    cmd,t=_tables(env,command_name);sensor=env.scene['contact_forces']
    ids=t['sensor_ids']
    force=sensor.data.net_forces_w_history[:,:,ids,2].clamp(min=0)
    soft_contact=(force/20.).clamp(max=1)
    mismatch=(soft_contact-t['planned'][cmd.time_steps,None]).abs().mean((-1,-2))
    return (1-mismatch)*t['high'][cmd.time_steps]*(env.episode_length_buf>1)

def COM_vertical_penalty(env,command_name,scale=.15):
    cmd,t=_tables(env,command_name);robot=cmd.robot
    weight=t['mass_weights']
    actual=(robot.data.body_lin_vel_w[:,:,2]*weight).sum(-1)
    reference=(cmd.motion._body_lin_vel_w[cmd.time_steps,:,2]*weight).sum(-1)
    error=(actual-reference)/scale
    return (torch.sqrt(1+error.square())-1).clamp(max=5.)*t['high'][cmd.time_steps]

def install(cfg,profile):
    from isaaclab.managers import RewardTermCfg
    cfg.rewards.motion_support_load_band=RewardTermCfg(func=continuous_load_penalty,weight=-1.,params={'command_name':'motion'})
    cfg.rewards.motion_reference_contact=RewardTermCfg(func=reference_contact_reward,weight=.5,params={'command_name':'motion'})
    if profile=='contact-com':
        cfg.rewards.motion_support_COM_vertical=RewardTermCfg(func=COM_vertical_penalty,weight=-1.,params={'command_name':'motion','scale':.15})
