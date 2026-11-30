"""A3 足部、关节及支撑奖励。脚底高度表必须和目标 NPZ 同帧。"""
import torch

def joint_pose_tracking(env, command_name='motion', std=0.5):
    cmd=env.command_manager.get_term(command_name)
    return torch.exp(-(cmd.robot_joint_pos-cmd.joint_pos).square().mean(-1)/(std*std))

def install(cfg,profile="base"):
    from isaaclab.managers import RewardTermCfg
    from whole_body_tracking.tasks.tracking import mdp
    cfg.rewards.a3_joint_pose=RewardTermCfg(func=joint_pose_tracking,weight=1.,params={'std':.5})
    feet=['left_ankle_roll_Link','right_ankle_roll_Link']
    cfg.rewards.a3_feet_position=RewardTermCfg(func=mdp.motion_relative_body_position_error_exp,weight=1.5,params={'command_name':'motion','std':.15,'body_names':feet})
    cfg.rewards.a3_feet_orientation=RewardTermCfg(func=mdp.motion_relative_body_orientation_error_exp,weight=.75,params={'command_name':'motion','std':.3,'body_names':feet})

    if profile in ['lift','precision','precision_support','precision_landmarks']:
        cfg.rewards.a3_leg_pose=RewardTermCfg(func=leg_pose_tracking,weight=1.5,params={'std':.4})
        cfg.rewards.a3_feet_velocity=RewardTermCfg(func=mdp.motion_global_body_linear_velocity_error_exp,weight=1.,params={'command_name':'motion','std':.5,'body_names':feet})

    if profile in ['precision','precision_support','precision_landmarks']:
        wrists=['left_wrist_yaw_Link','right_wrist_yaw_Link']
        cfg.rewards.a3_wrists_position=RewardTermCfg(func=mdp.motion_relative_body_position_error_exp,weight=3.,params={'command_name':'motion','std':.20,'body_names':wrists})
        cfg.rewards.a3_wrists_orientation=RewardTermCfg(func=mdp.motion_relative_body_orientation_error_exp,weight=1.5,params={'command_name':'motion','std':.60,'body_names':wrists})
        cfg.rewards.a3_wrists_velocity=RewardTermCfg(func=mdp.motion_global_body_linear_velocity_error_exp,weight=.75,params={'command_name':'motion','std':.75,'body_names':wrists})
        cfg.rewards.a3_arm_pose=RewardTermCfg(func=arm_pose_tracking,weight=1.5,params={'std':.40})
        cfg.rewards.a3_feet_position.weight=2.;cfg.rewards.a3_feet_position.params['std']=.12
        cfg.rewards.a3_feet_velocity.weight=1.5;cfg.rewards.a3_feet_velocity.params['std']=.4

    if profile in ['precision_support','precision_landmarks']:
        cfg.rewards.a3_leg_pose.weight=2.
        cfg.rewards.a3_feet_orientation.weight=1.25
        cfg.rewards.a3_support_velocity=RewardTermCfg(func=stationary_support_velocity,weight=1.5,params={'std':.15})

    if profile=='precision_landmarks':
        cfg.rewards.a3_feet_orientation.weight=1.5
        cfg.rewards.a3_foot_landmarks=RewardTermCfg(func=foot_landmark_tracking,weight=2.,params={'std':.12})

    cfg.rewards.a3_anchor_xy_dense=RewardTermCfg(func=anchor_xy_dense,weight=1.5,params={'scale':.3})

def leg_pose_tracking(env,command_name='motion',std=.4):
    cmd=env.command_manager.get_term(command_name)
    if not hasattr(cmd,'_t27_leg_ids'):
        cmd._t27_leg_ids=[i for i,n in enumerate(cmd.robot.joint_names)if any(t in n for t in ['hip_','knee_','ankle_'])]
    e=cmd.robot_joint_pos[:,cmd._t27_leg_ids]-cmd.joint_pos[:,cmd._t27_leg_ids]
    return torch.exp(-e.square().mean(-1)/(std*std))

def arm_pose_tracking(env,command_name='motion',std=.4):
    cmd=env.command_manager.get_term(command_name)
    if not hasattr(cmd,'_t28_arm_ids'):
        cmd._t28_arm_ids=[i for i,n in enumerate(cmd.robot.joint_names)if any(t in n for t in ['shoulder_','elbow_','wrist_'])]
    e=cmd.robot_joint_pos[:,cmd._t28_arm_ids]-cmd.joint_pos[:,cmd._t28_arm_ids]
    return torch.exp(-e.square().mean(-1)/(std*std))

def stationary_support_velocity(env,command_name='motion',std=.15):
    # Reference-dependent contact phase reward, no force/controller assistance.
    cmd=env.command_manager.get_term(command_name)
    if not hasattr(cmd,'_t28_ref_sole'):
        import numpy as np
        from pathlib import Path
        cmd._t28_ref_sole=torch.as_tensor(np.load(Path(cmd.cfg.motion_file).with_suffix('.sole.npy')),device=cmd.device,dtype=torch.float)
        cmd._t28_foot_ids=[cmd.cfg.body_names.index(s+'_ankle_roll_Link')for s in ['left','right']]
    ids=cmd._t28_foot_ids
    mask=(cmd._t28_ref_sole[cmd.time_steps]<.02)&(cmd.body_lin_vel_w[:,ids].norm(dim=-1)<.15)
    speed2=cmd.robot_body_lin_vel_w[:,ids].square().sum(-1)
    return (torch.exp(-speed2/(std*std))*mask).sum(-1)/mask.sum(-1).clamp_min(1)

def foot_landmark_tracking(env,command_name='motion',std=.12):
    from isaaclab.utils.math import quat_apply
    cmd=env.command_manager.get_term(command_name)
    if not hasattr(cmd,'_t28_foot_offsets'):
        from kinematics import LINKS,origin
        offsets=[]
        for side in ['left','right']:
            points=[]
            for suffix,sign in [('toe_clean_distal_native_capsule',1),('rear_heel_native_capsule',-1)]:
                c=next(c for c in LINKS[side+'_ankle_roll_Link'].findall('collision')if c.attrib['name']==side+'_'+suffix)
                off=origin(c.find('origin'))[:3,3].copy();off[0]+=sign*float(c.find('geometry/capsule').attrib['radius']);points.append(off)
            offsets.append(points)
        cmd._t28_foot_offsets=torch.as_tensor(__import__('numpy').array(offsets),device=cmd.device,dtype=torch.float)
        cmd._t28_foot_ids=[cmd.cfg.body_names.index(s+'_ankle_roll_Link')for s in ['left','right']]
    ids=cmd._t28_foot_ids
    off=cmd._t28_foot_offsets[None].expand(env.num_envs,-1,-1,-1)
    aq=cmd.robot_body_quat_w[:,ids,None].expand(-1,-1,2,-1)
    rq=cmd.body_quat_relative_w[:,ids,None].expand(-1,-1,2,-1)
    actual=cmd.robot_body_pos_w[:,ids,None]+quat_apply(aq.reshape(-1,4),off.reshape(-1,3)).reshape(env.num_envs,2,2,3)
    target=cmd.body_pos_relative_w[:,ids,None]+quat_apply(rq.reshape(-1,4),off.reshape(-1,3)).reshape(env.num_envs,2,2,3)
    # Per-foot bounded signal avoids one difficult swing masking a well-placed support foot.
    return torch.exp(-(actual-target).square().sum(-1).mean(-1)/(std*std)).mean(-1)

def anchor_xy_dense(env,command_name='motion',scale=.3,single_off=False):
    cmd=env.command_manager.get_term(command_name)
    radius=(cmd.robot_anchor_pos_w[:,:2]-cmd.anchor_pos_w[:,:2]).norm(dim=-1)/scale
    score=1.-torch.where(radius<=1,.5*radius.square(),radius-.5)
    if single_off:
        t=cmd.time_steps.float()/50
        off=((120.-t)/2.).clamp(0,1)
        on=((t-130.5)/1.5).clamp(0,1)
        score=score*torch.maximum(off,on)
    return score
