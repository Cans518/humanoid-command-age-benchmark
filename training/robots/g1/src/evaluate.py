"""G1 冻结策略的 Isaac 评估。匹配最终权重的 Balance 观察并保留原任务终止阈值。"""
import argparse
import gc
import hashlib
import json
import shutil
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OFFICIAL = ROOT / 'vendor/whole_body_tracking'
sys.path.insert(0, str(OFFICIAL / 'source/whole_body_tracking'))
sys.path.insert(1, str(ROOT / 'tools'))
from isaaclab.app import AppLauncher

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--plan', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--export-policy',action='store_true',help='After recording evaluation, export the frozen selected actor with the original exporter; no additional simulation')
p.add_argument('--record-observations', action='store_true', help='Diagnostic trace; no policy/physics changes')
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
args.output.mkdir(parents=True, exist_ok=False)
shutil.copy2(Path(__file__).resolve(),args.output/'evaluator_source_snapshot.py')
plan = json.loads(args.plan.read_text())
assert len(plan['checkpoints']) == 1, 'N10 requires exactly one checkpoint per fresh process'
launcher = AppLauncher(args)
app = launcher.app
env = None
try:
    import gymnasium as gym
    import numpy as np
    import torch
    import whole_body_tracking
    import whole_body_tracking.tasks
    from isaaclab_tasks.utils import load_cfg_from_registry
    from isaaclab.utils.math import quat_error_magnitude
    from rsl_rl.modules import ActorCritic, EmpiricalNormalization
    from compiled_robot import apply_compiled_spawn

    assert str(OFFICIAL) in whole_body_tracking.__file__
    torch.set_num_threads(4)
    motion_path = ROOT / plan['motion']
    manifest = json.loads(motion_path.with_suffix('.manifest.json').read_text())
    assert hashlib.sha256(motion_path.read_bytes()).hexdigest() == manifest['npz_sha256']
    cases = plan['cases']
    n = len(cases)
    checkpoint_probe=torch.load(ROOT/plan['checkpoints'][0]['path'],weights_only=False,map_location='cpu')
    balance_mode='actor.0.balance_weight' in checkpoint_probe['model_state_dict']
    actor_dims=164 if balance_mode else 160
    del checkpoint_probe
    cfg = load_cfg_from_registry('Tracking-Flat-G1-v0', 'env_cfg_entry_point')
    if balance_mode:
        from balance_observation import install as install_balance_observation
        install_balance_observation(cfg)
        for source in ['balance_observation.py','balance_policy.py']:
            shutil.copy2(HERE/source,args.output/source)
    cfg.scene.num_envs = n
    cfg.scene.env_spacing = 10.
    cfg.seed = 20261116
    cfg.sim.device = args.device
    cfg.commands.motion.motion_file = str(motion_path)
    cfg.commands.motion.debug_vis = False
    for name in ['physics_material', 'add_joint_default_pos', 'base_com', 'push_robot']:
        setattr(cfg.events, name, None)
    cfg.observations.policy.enable_corruption = False
    cfg.episode_length_s = 180.
    apply_compiled_spawn(cfg.scene.robot)
    env = gym.make('Tracking-Flat-G1-v0', cfg=cfg).unwrapped
    if balance_mode:assert env.observation_manager.active_terms['policy'][-1]=='balance_state'
    cmd = env.command_manager.get_term('motion')
    robot = env.scene['robot']
    assert list(robot.joint_names) == manifest['joint_names']
    assert list(robot.body_names) == manifest['body_names']
    policy_cfg = load_cfg_from_registry('Tracking-Flat-G1-v0', 'rsl_rl_cfg_entry_point').policy.to_dict()
    policy_cfg.pop('class_name')
    if balance_mode:
        from balance_policy import ActorCriticBalance
        actor=ActorCriticBalance(actor_dims,286,29,**policy_cfg).to(args.device)
    else:
        actor=ActorCritic(actor_dims,286,29,**policy_cfg).to(args.device)
    norm=EmpiricalNormalization(shape=[actor_dims]).to(args.device)
    starts = torch.tensor([c['start_frame'] for c in cases], device=args.device, dtype=torch.long)
    full_steps = cmd.motion.time_step_total - 1 - starts
    requested = torch.tensor([c.get('steps') or int(full_steps[i]) for i, c in enumerate(cases)], device=args.device)
    requested = torch.minimum(requested, full_steps)
    assert bool((requested > 0).all())
    results = []
    sensor = env.scene['contact_forces']
    foot_sensor_ids = [sensor.body_names.index(s) for s in ['left_ankle_roll_link', 'right_ankle_roll_link']]
    foot_robot_ids = [robot.body_names.index(s+'_ankle_roll_link') for s in ['left','right']]
    masses = robot.data.default_mass.to(args.device)
    mass_weights = masses / masses.sum(-1,keepdim=True)
    runtime = {'mass_kg': masses.sum(-1).cpu().tolist(), 'joint_names': robot.joint_names,
               'effort_limits': robot.data.joint_effort_limits.cpu().tolist(),
               'physics_dt': cfg.sim.dt, 'control_dt': cfg.sim.dt*cfg.decimation,
               'joint_force_note':'Projected incoming joint reaction from PhysX, not isolated actuator torque.'}
    (args.output/'runtime.json').write_text(json.dumps(runtime,indent=2)+'\n')

    for entry in plan['checkpoints']:
        started = time.monotonic()
        dest = args.output / entry['label']
        dest.mkdir()
        checkpoint = ROOT / entry['path']
        state = torch.load(checkpoint, weights_only=False, map_location=args.device)
        actor.load_state_dict(state['model_state_dict'])
        norm.load_state_dict(state['obs_norm_state_dict'])
        actor.eval()
        norm.eval()
        env.reset()
        cmd.time_steps[:] = starts
        q0 = cmd.joint_pos.clone()
        dq0 = cmd.joint_vel.clone()
        root0 = torch.cat([cmd.body_pos_w[:, 0], cmd.body_quat_w[:, 0],
                           cmd.body_lin_vel_w[:, 0], cmd.body_ang_vel_w[:, 0]], -1)
        root0[:, 7:10] += torch.tensor([c.get('dv', [0., 0., 0.]) for c in cases], device=args.device)
        robot.write_joint_state_to_sim(q0, dq0)
        robot.write_root_state_to_sim(root0)
        env.action_manager.reset()
        env.observation_manager.reset()
        sensor.reset()
        env.episode_length_buf.zero_()
        env.scene.write_data_to_sim()
        env.sim.forward()
        env.scene.update(dt=cfg.sim.dt)
        cmd.time_steps[:] = starts - 1
        cmd._update_command()
        obs = env.observation_manager.compute()['policy']
        assert torch.max(torch.abs(obs[:, :29] - q0)) < 1e-6
        assert torch.max(torch.abs(robot.data.joint_pos - q0)) < 1e-5
        initial_obs = obs.cpu().numpy().copy()
        live = torch.ones(n, dtype=torch.bool, device=args.device)
        lengths = torch.zeros(n, dtype=torch.long, device=args.device)
        reasons = [[] for _ in cases]
        sums = {k: torch.zeros(n, device=args.device) for k in ['joint', 'world', 'removed']}
        keys = ['q', 'dq', 'root_state', 'body_pos', 'body_quat', 'body_vel', 'body_ang_vel', 'action',
                'target', 'torque_estimate', 'foot_contact_force', 'live', 'frame']
        if args.record_observations:
            keys.append('pre_action_obs')
        traj = {k: [] for k in keys}
        sub = {k: [] for k in ['frame_fractional','live','foot_force','foot_pos','foot_quat','foot_vel','foot_angvel','COM_pos','COM_vel','projected_joint_force']}
        projected_available = False  # N12 full-length recorder omits large optional6D reaction diagnostic; physics unchanged
        physics_before = env.sim.current_time_step_index
        # Persistent Isaac buffers must remain writable on the next env.reset.
        # inference_mode can create cached inference tensors that reset mutates.
        with torch.no_grad():
            for step in range(int(requested.max())):
                # Fixed additive velocity impulses. Never reset, hold or assist active cases.
                for case_index, case in enumerate(cases):
                    for push in case.get('pushes', []):
                        if step == push['frame'] - case['start_frame'] and live[case_index]:
                            velocity = robot.data.root_vel_w[case_index:case_index+1].clone()
                            velocity[:, :3] += torch.tensor(push['dv'],device=args.device)
                            robot.write_root_velocity_to_sim(velocity, env_ids=torch.tensor([case_index],device=args.device))
                            env.scene.write_data_to_sim()
                            env.sim.forward()
                            env.scene.update(dt=0.)
                            obs = env.observation_manager.compute()['policy']
                actions = actor.act_inference(norm(obs))
                actions[~live] = 0.
                if not torch.isfinite(actions).all():
                    raise RuntimeError('Nonfinite action')
                env.action_manager.process_action(actions)
                for sub_index in range(cfg.decimation):
                    env._sim_step_counter += 1
                    env.action_manager.apply_action()
                    env.scene.write_data_to_sim()
                    env.sim.step(render=False)
                    env.scene.update(dt=cfg.sim.dt)
                    # Read-only measurements after each unchanged physics step.
                    values = {'frame_fractional': cmd.time_steps.float()+(sub_index+1)/cfg.decimation,
                              'live':live, 'foot_force':sensor.data.net_forces_w[:,foot_sensor_ids],
                              'foot_pos':robot.data.body_pos_w[:,foot_robot_ids]-env.scene.env_origins[:,None],
                              'foot_quat':robot.data.body_quat_w[:,foot_robot_ids],
                              'foot_vel':robot.data.body_lin_vel_w[:,foot_robot_ids],
                              'foot_angvel':robot.data.body_ang_vel_w[:,foot_robot_ids],
                              'COM_pos':(robot.data.body_com_pos_w*mass_weights[:,:,None]).sum(1)-env.scene.env_origins,
                              'COM_vel':(robot.data.body_lin_vel_w*mass_weights[:,:,None]).sum(1)}
                    if projected_available:
                        try:
                            values['projected_joint_force']=robot.root_physx_view.get_dof_projected_joint_forces()
                        except Exception as error:
                            projected_available=False
                            runtime['projected_joint_force_error']=str(error)
                    for key,value in values.items():sub[key].append(value.cpu().numpy().copy())
                env.episode_length_buf += 1
                env.common_step_counter += 1
                # Match official env.step: termination uses the pre-advance target.
                env.termination_manager.compute()
                failed = env.termination_manager.terminated.clone()
                just_failed = live & failed
                for j in torch.where(just_failed)[0].tolist():
                    reasons[j] = [name for name in env.termination_manager.active_terms
                                  if bool(env.termination_manager.get_term(name)[j])]
                # Completed/inactive slots may reach the end earlier; hold their
                # reference at the last frame. Active cases never wrap or reset.
                cmd.time_steps.clamp_(max=cmd.motion.time_step_total - 2)
                cmd._update_command()
                assert bool((cmd.time_steps[live] == (starts + step + 1)[live]).all())
                actual = cmd.robot_body_pos_w
                delta = actual - cmd.body_pos_w
                values = [(robot.data.joint_pos - cmd.joint_pos).square().mean(-1),
                          delta.square().sum(-1).mean(-1),
                          (delta - delta[:, :1]).square().sum(-1).mean(-1)]
                for key, value in zip(sums, values):
                    sums[key] += torch.where(live, value, 0.)
                lengths += live.long()
                fields = {
                    'q': robot.data.joint_pos, 'dq': robot.data.joint_vel,
                    'root_state': robot.data.root_state_w,
                    'body_pos': actual - env.scene.env_origins[:, None],
                    'body_quat': cmd.robot_body_quat_w,
                    'body_vel': cmd.robot_body_lin_vel_w,
                    'body_ang_vel': cmd.robot_body_ang_vel_w,
                    'action': actions,
                    'target': env.action_manager.get_term('joint_pos').processed_actions,
                    'torque_estimate': robot.data.applied_torque,
                    'foot_contact_force': sensor.data.net_forces_w[:, foot_sensor_ids],
                    'live': live, 'frame': cmd.time_steps,
                }
                if args.record_observations:
                    fields['pre_action_obs'] = obs
                for key, value in fields.items():
                    traj[key].append(value.cpu().numpy().copy())
                live &= ~failed
                live &= lengths < requested
                obs = env.observation_manager.compute()['policy']
                if not bool(live.any()):
                    break
        np.savez_compressed(dest/'substeps.npz', **{k:np.stack(v) for k,v in sub.items() if v})
        (args.output/'runtime.json').write_text(json.dumps(runtime,indent=2)+'\n')
        records = []
        for j, case in enumerate(cases):
            metrics = {key + '_rmse': float(torch.sqrt(value[j] / lengths[j].clamp(min=1)))
                       for key, value in sums.items()}
            completed = not reasons[j] and int(lengths[j]) == int(requested[j])
            records.append({**case, 'control_intervals': int(lengths[j]),
                            'seconds': float(lengths[j]) * .02, 'requested_intervals': int(requested[j]),
                            'completed_window': completed,
                            'completed_whole_motion': completed and case['start_frame'] == 0 and int(requested[j]) == int(full_steps[j]),
                            'termination_reasons': reasons[j], **metrics})
        arrays = {key: np.stack(value) for key, value in traj.items()}
        np.savez_compressed(dest / 'trajectory.npz', **arrays, initial_obs=initial_obs,
                            initial_q=q0.cpu().numpy(), initial_dq=dq0.cpu().numpy(),
                            initial_root_state=root0.cpu().numpy(), env_origins=env.scene.env_origins.cpu().numpy(),
                            foot_com_pos_b=robot.data.com_pos_b[:,[robot.body_names.index(s+'_ankle_roll_link') for s in ['left','right']]].cpu().numpy())
        summary = {'label': entry['label'], 'checkpoint': str(checkpoint),
                   'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                   'reference': str(motion_path), 'reference_sha256': manifest['npz_sha256'],
                   'actual_module': whole_body_tracking.__file__, 'cases': records,
                   'auto_reset': False, 'active_reference_wrap': False, 'assistance': False,
                   'termination': 'original terms checked before reference advance',
                   'one_checkpoint_per_fresh_process': True, 'nominal_independent_processes': False, 'randomization': False, 'controlled_midrun_velocity_impulses': True,
                   'evaluator_source': str(Path(__file__).resolve()),'evaluator_sha256':hashlib.sha256((args.output/'evaluator_source_snapshot.py').read_bytes()).hexdigest(),'balance_observation_version': 'link-origin-relative-xy-vxy-v1' if balance_mode else None,'actor_observation_dims':actor_dims,
                   'physics_substeps_per_environment': env.sim.current_time_step_index - physics_before,
                   'evaluation_decisions_including_inactive': len(traj['q']) * n,
                   'valid_case_decisions': int(lengths.sum()), 'ppo_updates': 0, 'optimizer_updates': 0,
                   'torque_estimate_note': 'Isaac implicit-drive estimate; not measured hardware/solver joint force',
                   'wall_seconds': time.monotonic() - started}
        if args.export_policy:
            from whole_body_tracking.utils.exporter import export_motion_policy_as_onnx,attach_onnx_metadata
            export_motion_policy_as_onnx(env,actor,path=str(dest/'export'),normalizer=norm)
            # Evaluation disables the event that normally caches the nominal
            # posture. Supply its unchanged nominal value for metadata only,
            # after every physics step and trace have already been recorded.
            if not hasattr(robot.data, 'default_joint_pos_nominal'):
                robot.data.default_joint_pos_nominal = robot.data.default_joint_pos[0].clone()
            attach_onnx_metadata(env,'local/'+entry['label'],str(dest/'export'))
            summary['frozen_policy_export']=str(dest/'export/policy.onnx')
            summary['export_additional_physics_steps']=0
        (dest / 'result.json').write_text(json.dumps(summary, indent=2) + '\n')
        results.append(summary)
        print('EVALUATED', entry['label'], 'completed', sum(x['completed_window'] for x in records),
              '/', n, 'median q', np.median([x['joint_rmse'] for x in records]), flush=True)
        del traj, arrays, state
        gc.collect()
    (args.output / 'result.json').write_text(json.dumps({'evaluations': results}, indent=2) + '\n')
except BaseException:
    import traceback
    detail=traceback.format_exc()
    (args.output/'error.txt').write_text(detail)
    print(detail,flush=True)
    raise
finally:
    if env is not None:
        env.close()
    from isaaclab.sim import SimulationContext
    SimulationContext.clear_instance()
    app.close(wait_for_replicator=False)
