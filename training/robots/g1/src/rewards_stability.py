"""Task-space stabilization using unchanged upstream tracking reward functions."""

def install_stability_rewards(cfg, profile):
    if profile in ('contact-load','contact-com','contact-balance','contact-balance-entry'):
        install_stability_rewards(cfg,'rate-angular' if profile=='contact-balance-entry' else 'sole-drift')
        from rewards_continuous import install
        install(cfg,profile)
        if profile in ('contact-balance','contact-balance-entry'):
            from rewards_balance import install as install_balance
            install_balance(cfg)
        return
    requested_profile = profile
    if profile in ('sole-velocity', 'sole-drift', 'sole-balanced'):
        profile = 'rate-angular'
    from isaaclab.managers import RewardTermCfg
    from whole_body_tracking.tasks.tracking import mdp
    bodies = ['pelvis', 'torso_link']
    cfg.rewards.motion_balance_linear_velocity = RewardTermCfg(
        func=mdp.motion_global_body_linear_velocity_error_exp, weight=.75,
        params={'command_name': 'motion', 'std': .25, 'body_names': bodies})
    cfg.rewards.motion_balance_angular_velocity = RewardTermCfg(
        func=mdp.motion_global_body_angular_velocity_error_exp, weight=.75,
        params={'command_name': 'motion', 'std': .4, 'body_names': bodies})
    cfg.rewards.motion_balance_tilt = RewardTermCfg(
        func=mdp.motion_relative_body_orientation_error_exp, weight=.5,
        params={'command_name': 'motion', 'std': .15, 'body_names': bodies})
    if profile in ('soft-joint','soft-wide','wide-anchor','soft-stance','broad-stance','rate-3','rate-huber','rate-huber2','rate-force','rate-angular'):
        cfg.rewards.motion_leg_pose.weight = .375
        cfg.rewards.motion_knee_pose.weight = .375


    if profile == 'anchored-twist':
        cfg.rewards.motion_global_anchor_pos.weight = 1.0

    if profile in ('soft-wide','wide-anchor','soft-stance','broad-stance','rate-3','rate-huber','rate-huber2','rate-force','rate-angular'):
        cfg.rewards.motion_balance_linear_velocity.params['std'] = .6
        cfg.rewards.motion_balance_angular_velocity.params['std'] = 1.2

    if profile == 'wide-anchor':
        cfg.rewards.motion_global_anchor_pos.weight = 2.0

    if profile in ('soft-stance','broad-stance'):
        cfg.rewards.motion_stance_velocity = RewardTermCfg(
            func=stance_velocity_reward, weight=2.0,
            params={'command_name':'motion','std':(.60 if profile == 'broad-stance' else .20)})

    if profile in ('rate-3','rate-huber','rate-huber2','rate-force','rate-angular'):
        cfg.rewards.action_rate_l2.weight = -.3

    if profile in ('rate-huber','rate-huber2','rate-force','rate-angular'):
        cfg.rewards.motion_support_huber = RewardTermCfg(
            func=support_huber_penalty, weight=(-2. if profile in ('rate-huber2','rate-force','rate-angular') else -1.),
            params={'command_name':'motion','scale':.3})


    if profile in ('rate-force','rate-angular'):
        cfg.rewards.motion_single_force_change = RewardTermCfg(
            func=single_force_change_penalty, weight=-.5,
            params={'command_name':'motion','scale_bodyweight':.25})

    if profile == 'rate-angular':
        cfg.rewards.motion_support_angular_huber = RewardTermCfg(
            func=support_angular_huber_penalty, weight=-.5,
            params={'command_name':'motion','scale':1.5})

    if requested_profile in ('sole-velocity', 'sole-drift'):
        cfg.rewards.motion_single_sole_velocity = RewardTermCfg(
            func=single_sole_velocity_penalty, weight=-1.,
            params={'command_name':'motion','scale':.10})

    if requested_profile in ('sole-drift', 'sole-balanced'):
        cfg.rewards.motion_single_relative_displacement = RewardTermCfg(
            func=(ramped_relative_displacement_penalty if requested_profile=='sole-balanced' else single_relative_displacement_penalty), weight=-1.,
            params={'command_name':'motion','scale':.10})


def ramped_relative_displacement_penalty(env, command_name, scale):
    """50 PPO updates (24 control steps/update) linear penalty curriculum."""
    cost=single_relative_displacement_penalty(env,command_name,scale)
    gain=min(1.,max(0.,env.common_step_counter/(50.*24.)))
    return cost*gain


def single_relative_displacement_penalty(env, command_name, scale):
    """Episode-relative foot displacement, reset-safe; reward only, no forces.

    Entry translation is removed independently for each reference stance.
    Legal reference displacement is subtracted. Cache is intentionally reset
    with the new simulation on resume, like the existing force-difference cost.
    """
    import numpy as np
    import torch
    cmd=env.command_manager.get_term(command_name);step=env.common_step_counter
    previous=getattr(env,'_n09_drift_previous',None)
    if previous is not None and previous['step']==step:
        return previous['cost']
    if not hasattr(env,'_n09_drift_mask'):
        with np.load(cmd.cfg.motion_file) as z:
            c=z['planned_contact'].astype(bool);cl=z['sole_clearance']
        high=(c.sum(-1)==1)&(cl.max(-1)>.10)&(cl.min(-1)<.008)
        env._n09_drift_mask=torch.tensor(c&high[:,None],device=env.device)
    ids=[cmd.cfg.body_names.index(s+'_ankle_roll_link') for s in ['left','right']]
    mask=env._n09_drift_mask[cmd.time_steps]
    offset=cmd.robot_body_pos_w[:,ids,:2]-cmd.body_pos_w[:,ids,:2]
    anchor=offset.clone()
    if previous is not None and previous['step']+1==step:
        continuous=(cmd.time_steps==previous['frame']+1)&(env.episode_length_buf>1)
        keep=mask&previous['mask']&continuous[:,None]
        anchor=torch.where(keep[:,:,None],previous['anchor'],anchor)
    displacement=(offset-anchor).square().sum(-1)
    cost=((torch.sqrt(1+displacement/scale**2)-1).clamp(max=5.)*mask).sum(-1)
    env._n09_drift_previous={'step':step,'frame':cmd.time_steps.clone(),
                            'mask':mask.clone(),'anchor':anchor.clone(),'cost':cost}
    return cost


def single_sole_velocity_penalty(env, command_name, scale):
    """Reference contact geometry velocity, including rotation, without force gating.

    This is a local engineering extension, not an upstream published reward.
    Only the high single-support reference phase is active. Foot endpoint
    weights use reference geometry, so lifting/rolling cannot disable the cost.
    """
    import numpy as np
    import torch
    from isaaclab.utils.math import quat_apply
    from contact_geometry import foot_capsule_endpoints
    cmd=env.command_manager.get_term(command_name)
    if not hasattr(env,'_n09_sole_geometry'):
        with np.load(cmd.cfg.motion_file) as z:
            contact=z['planned_contact'].astype(bool);clear=z['sole_clearance']
        active=(contact.sum(-1)==1)&(clear.max(-1)>.10)&(clear.min(-1)<.008)
        mask=contact&active[:,None]
        padded=np.pad(mask.astype(np.float32),((2,2),(0,0)),mode='edge')
        fade=np.stack([np.convolve(padded[:,k],np.ones(5)/5,mode='valid') for k in range(2)],axis=-1)
        env._n09_sole_geometry={
            'points':torch.tensor(np.array(foot_capsule_endpoints()),device=env.device,dtype=torch.float32),
            'mask':torch.tensor(fade,device=env.device,dtype=torch.float32)}
    cache=env._n09_sole_geometry;points=cache['points']
    ids=[cmd.cfg.body_names.index(s+'_ankle_roll_link') for s in ['left','right']]
    n=env.num_envs;k=points.shape[1]
    local=points[None,:,:,:3].expand(n,-1,-1,-1)
    aq=cmd.robot_body_quat_w[:,ids,None,:].expand(-1,-1,k,-1)
    rq=cmd.body_quat_w[:,ids,None,:].expand(-1,-1,k,-1)
    ar=quat_apply(aq.reshape(-1,4),local.reshape(-1,3)).reshape(n,2,k,3)
    rr=quat_apply(rq.reshape(-1,4),local.reshape(-1,3)).reshape(n,2,k,3)
    z=rr[...,2]-points[None,:,:,3]
    weight=torch.softmax(-(z-z.min(-1,keepdim=True).values)/.005,dim=-1)
    # Isaac body_lin_vel_w is COM velocity, while body poses are link poses.
    # Subtract the rotated link->COM offset before computing point velocity.
    if 'com' not in cache:
        robot_ids=[cmd.body_indexes[i] for i in ids]
        cache['com']=cmd.robot.data.com_pos_b[:,robot_ids].clone()
        expected=torch.tensor([.026505,0.,-.016425],device=env.device)
        assert torch.allclose(cache['com'],expected.expand_as(cache['com']),atol=1e-6)
    com=cache['com'][:,:,None,:].expand(-1,-1,k,-1)
    ac=quat_apply(aq.reshape(-1,4),com.reshape(-1,3)).reshape(n,2,k,3)
    rc=quat_apply(rq.reshape(-1,4),com.reshape(-1,3)).reshape(n,2,k,3)
    av=cmd.robot_body_lin_vel_w[:,ids,None,:]+torch.cross(cmd.robot_body_ang_vel_w[:,ids,None,:].expand_as(ar),ar-ac,dim=-1)
    rv=cmd.body_lin_vel_w[:,ids,None,:]+torch.cross(cmd.body_ang_vel_w[:,ids,None,:].expand_as(rr),rr-rc,dim=-1)
    error=(av[...,:2]-rv[...,:2]).square().sum(-1)
    cost=(torch.sqrt(1+error/scale**2)-1).clamp(max=5.)
    return ((cost*weight).sum(-1)*cache['mask'][cmd.time_steps]).sum(-1)

def stance_velocity_reward(env, command_name, std):
    import numpy as np
    import torch
    cmd=env.command_manager.get_term(command_name)
    if not hasattr(env,'_n07_high_stance_mask'):
        with np.load(cmd.cfg.motion_file) as z:
            contact=z['planned_contact'].astype(bool);clear=z['sole_clearance']
        swing=np.argmax(~contact,axis=-1);stance=1-swing;ix=np.arange(len(contact))
        active=(contact.sum(-1)==1)&(clear[ix,swing]>.10)&(clear[ix,stance]<.008)
        mask=np.zeros_like(contact);mask[ix[active],stance[active]]=True
        env._n07_high_stance_mask=torch.tensor(mask,device=env.device,dtype=torch.float32)
    ids=[cmd.cfg.body_names.index(side+'_ankle_roll_link')for side in ['left','right']]
    mask=env._n07_high_stance_mask[cmd.time_steps]
    error=(cmd.robot_body_lin_vel_w[:,ids]-cmd.body_lin_vel_w[:,ids]).square().sum(-1)
    reward=(torch.exp(-error/std**2)*mask).sum(-1)/mask.sum(-1).clamp(min=1)
    return torch.where(mask.any(-1),reward,torch.ones_like(reward))


def support_huber_penalty(env, command_name, scale):
    import numpy as np
    import torch
    cmd=env.command_manager.get_term(command_name)
    if not hasattr(env,'_n08_support_weights'):
        with np.load(cmd.cfg.motion_file) as z:
            raw=(z['planned_contact'].astype(bool)&(z['sole_clearance']<.008)).astype(np.float32)
        # 0.1s fade of reference-only mask; policy cannot avoid cost by lifting support.
        padded=np.pad(raw,((2,2),(0,0)),mode='edge')
        smooth=np.stack([np.convolve(padded[:,k],np.ones(5)/5,mode='valid')for k in range(2)],axis=-1)
        env._n08_support_weights=torch.tensor(smooth,device=env.device,dtype=torch.float32)
    ids=[cmd.cfg.body_names.index(side+'_ankle_roll_link')for side in ['left','right']]
    weight=env._n08_support_weights[cmd.time_steps]
    error=(cmd.robot_body_lin_vel_w[:,ids]-cmd.body_lin_vel_w[:,ids]).square().sum(-1)
    # Pseudo-Huber retains separation for larger errors; bounded against reset outliers.
    cost=(torch.sqrt(1+error/scale**2)-1).clamp(max=5.)
    return (cost*weight).sum(-1)/weight.sum(-1).clamp(min=1.)


def single_force_change_penalty(env, command_name, scale_bodyweight):
    """Load continuity during sustained high single support; reset-safe 50Hz cache."""
    import numpy as np
    import torch
    cmd = env.command_manager.get_term(command_name)
    step = env.common_step_counter
    previous = getattr(env, '_n08_force_previous', None)
    if previous is not None and previous['step'] == step:
        return previous['cost']
    if not hasattr(env, '_n08_high_single'):
        with np.load(cmd.cfg.motion_file) as z:
            contact = z['planned_contact'].astype(bool)
            clear = z['sole_clearance']
        active = (contact.sum(-1) == 1) & (clear.max(-1) > .10) & (clear.min(-1) < .008)
        env._n08_high_single = torch.tensor(contact & active[:, None], device=env.device)
    mask = env._n08_high_single[cmd.time_steps]
    sensor = env.scene['contact_forces']
    ids = [sensor.body_names.index(side+'_ankle_roll_link') for side in ['left','right']]
    force = sensor.data.net_forces_w[:, ids, 2].clamp(min=0.)
    cost = torch.zeros(env.num_envs, device=env.device)
    if previous is not None and previous['step'] + 1 == step:
        continuous = (cmd.time_steps == previous['frame'] + 1) & (env.episode_length_buf > 1)
        active = mask & previous['mask'] & continuous[:, None]
        bodyweight = env.scene['robot'].data.default_mass.to(env.device).sum(-1) * abs(env.cfg.sim.gravity[2])
        delta = (force - previous['force']) / (scale_bodyweight * bodyweight[:, None]).clamp(min=1.)
        rho = (torch.sqrt(1 + delta.square()) - 1).clamp(max=5.)
        cost = (rho * active).sum(-1)
    env._n08_force_previous = {'step': step, 'frame': cmd.time_steps.clone(),
                              'force': force.clone(), 'mask': mask.clone(), 'cost': cost}
    return cost


def support_angular_huber_penalty(env, command_name, scale):
    import torch
    cmd = env.command_manager.get_term(command_name)
    if not hasattr(env, '_n08_support_weights'):
        # Initialize exactly the same reference-only support table as linear cost.
        support_huber_penalty(env, command_name, .3)
    ids = [cmd.cfg.body_names.index(side+'_ankle_roll_link') for side in ['left','right']]
    weight = env._n08_support_weights[cmd.time_steps]
    error = (cmd.robot_body_ang_vel_w[:, ids] - cmd.body_ang_vel_w[:, ids]).square().sum(-1)
    cost = (torch.sqrt(1 + error / scale**2) - 1).clamp(max=5.)
    return (cost * weight).sum(-1) / weight.sum(-1).clamp(min=1.)
