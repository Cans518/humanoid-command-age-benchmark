"""Local A3 adapter; locked G1/official source and historical archives stay untouched."""
from pathlib import Path
import json,copy
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
import isaaclab.sim as sim_utils
D=Path(__file__).resolve().parents[1]
PARAMS=json.loads((D/'config/robot_parameters.json').read_text())
FOOT_NAMES=['left_ankle_roll_Link','right_ankle_roll_Link']
BODY_NAMES=['pelvis_link','left_hip_roll_Link','left_knee_Link','left_ankle_roll_Link','right_hip_roll_Link','right_knee_Link','right_ankle_roll_Link','torso_Link','left_shoulder_roll_Link','left_elbow_Link','left_wrist_yaw_Link','right_shoulder_roll_Link','right_elbow_Link','right_wrist_yaw_Link']

def robot_cfg(prim_path='{ENV_REGEX_NS}/Robot'):
    acts={}
    for name,kw in PARAMS['actuators'].items():
        kw=copy.deepcopy(kw);kw.pop('dynamic_friction')
        acts[name]=ImplicitActuatorCfg(**kw)
    cfg=ArticulationCfg(prim_path=prim_path,spawn=sim_utils.UrdfFileCfg(asset_path=str(D/PARAMS['asset']),usd_dir=str(D/'assets/compiled'),usd_file_name='a3_089.usd',fix_base=False,merge_fixed_joints=True,replace_cylinders_with_capsules=True,activate_contact_sensors=True,rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False,retain_accelerations=False,linear_damping=0.,angular_damping=0.,max_linear_velocity=1000.,max_angular_velocity=1000.,max_depenetration_velocity=1.),articulation_props=sim_utils.ArticulationRootPropertiesCfg(enabled_self_collisions=True,solver_position_iteration_count=8,solver_velocity_iteration_count=4),joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.,damping=0.))),init_state=ArticulationCfg.InitialStateCfg(pos=tuple(PARAMS['initial_root_pos']),joint_pos=PARAMS['initial_joint_pos'],joint_vel={'.*':0.}),soft_joint_pos_limit_factor=.9,actuators=acts)
    filtered=D/'assets/compiled/a3_089_filtered.usd'
    if filtered.exists():
        old=cfg.spawn
        cfg.spawn=sim_utils.UsdFileCfg(usd_path=str(filtered),activate_contact_sensors=True,rigid_props=old.rigid_props,articulation_props=old.articulation_props)
    return cfg

def apply_filters():
    import omni.usd
    from pxr import UsdPhysics
    stage=omni.usd.get_context().get_stage()
    contract=json.loads((D/'assets/collision_pairs.json').read_text())
    roots=[p for p in stage.Traverse() if p.GetName()=='Robot']
    counts=[]
    for root in roots:
        for pair in contract['pairs']:
            a=stage.GetPrimAtPath(str(root.GetPath())+'/'+pair['body1']);b=stage.GetPrimAtPath(str(root.GetPath())+'/'+pair['body2'])
            if not a.IsValid() or not b.IsValid():raise RuntimeError('Collision pair missing: '+str(pair))
            UsdPhysics.FilteredPairsAPI.Apply(a).CreateFilteredPairsRel().AddTarget(b.GetPath())
        counts.append(str(root.GetPath()))
    return {'robot_roots':counts,'filters_per_robot':len(contract['pairs'])}

def filter_event(env,env_ids):
    env.a3_filters=apply_filters()

def tracking_cfg(motion,num_envs,seed,training):
    from whole_body_tracking.tasks.tracking.tracking_env_cfg import TrackingEnvCfg
    cfg=TrackingEnvCfg();cfg.scene.robot=robot_cfg();cfg.scene.num_envs=num_envs;cfg.seed=seed
    cfg.commands.motion.motion_file=str(motion);cfg.commands.motion.anchor_body_name='torso_Link';cfg.commands.motion.body_names=BODY_NAMES
    # Same upstream position-action scaling rule, using A3 actuator limits/gains.
    scale={}
    for kw in PARAMS['actuators'].values():
        for name in kw['joint_names_expr']:scale[name]=.25*kw['effort_limit_sim'][name]/kw['stiffness'][name]
    cfg.actions.joint_pos.scale=scale
    cfg.events.base_com.params['asset_cfg'].body_names='torso_Link'
    cfg.rewards.undesired_contacts.params['sensor_cfg'].body_names=[r'^(?!left_ankle_roll_Link$)(?!right_ankle_roll_Link$)(?!left_wrist_yaw_Link$)(?!right_wrist_yaw_Link$).+$']
    cfg.terminations.ee_body_pos.params['body_names']=[*FOOT_NAMES,'left_wrist_yaw_Link','right_wrist_yaw_Link']
    cfg.scene.terrain.visual_material=None
    if not training:
        for name in vars(cfg.events):
            if not name.startswith('_'):setattr(cfg.events,name,None)
        cfg.observations.policy.enable_corruption=False
    return cfg

def audit_filters():
    import omni.usd
    from pxr import UsdPhysics
    stage=omni.usd.get_context().get_stage();roots=[p for p in stage.Traverse() if p.GetName()=='Robot'];checks=[]
    contract=json.loads((D/'assets/collision_pairs.json').read_text())
    for root in roots:
        for pair in contract['pairs']:
            left=stage.GetPrimAtPath(str(root.GetPath())+'/'+pair['body1']);target=str(root.GetPath())+'/'+pair['body2'];actual=[str(x) for x in UsdPhysics.FilteredPairsAPI(left).GetFilteredPairsRel().GetTargets()]
            assert target in actual,(str(left.GetPath()),actual,target)
        checks.append(str(root.GetPath()))
    return {'robot_roots':checks,'filters_per_robot':3,'validated_without_runtime_USD_mutation':True}
