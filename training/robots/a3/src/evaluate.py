"""A3 冻结策略的 Isaac 评估。每个文件只评估一个权重。有效轨迹以目标的绝对帧编号对齐。"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OFFICIAL = ROOT / 'vendor/whole_body_tracking'
sys.path.insert(0, str(OFFICIAL / 'source/whole_body_tracking'))
sys.path.insert(1, str(HERE))
from isaaclab.app import AppLauncher

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--plan', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--record-substep-contacts',action='store_true',help='Record contacts at every native physics substep; no control change')
p.add_argument('--record-observations', action='store_true', help='Diagnostic trace; no policy/physics changes')
p.add_argument('--allow-env-reuse',action='store_true',help='Historical exploratory diagnostic only; final checkpoint comparisons require fresh process per model')
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
args.output.mkdir(parents=True, exist_ok=False)
plan = json.loads(args.plan.read_text())
assert len(plan['checkpoints'])==1 or args.allow_env_reuse,'Use one fresh process per checkpoint; see evaluate_fresh_each.py' # Prevent contact/solver history from affecting final model comparison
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
    from a3_config import tracking_cfg, audit_filters, FOOT_NAMES

    assert str(OFFICIAL) in whole_body_tracking.__file__
    torch.set_num_threads(4)
    motion_path = ROOT / plan['motion']
    manifest = json.loads(motion_path.with_suffix('.manifest.json').read_text())
    assert hashlib.sha256(motion_path.read_bytes()).hexdigest() == manifest['npz_sha256']
    cases = plan['cases']
    n = len(cases)
    from isaaclab.envs import ManagerBasedRLEnv
    cfg = tracking_cfg(motion_path,n,20261120,False)
    from actuator_profile import apply as apply_actuator_profile,audit as audit_actuator_profile
    apply_actuator_profile(cfg,float(plan['ankle_damping']))
    cfg.scene.env_spacing=10.
    cfg.sim.device=args.device
    cfg.commands.motion.debug_vis=False
    cfg.episode_length_s=max(20.,float(manifest["seconds"])+2.)
    env=ManagerBasedRLEnv(cfg=cfg)
    filters=audit_filters()
    cmd = env.command_manager.get_term('motion')
    robot = env.scene['robot']
    actuator_profile=audit_actuator_profile(robot,float(plan['ankle_damping']))
    (args.output/'ACTUATOR_PROFILE.json').write_text(json.dumps(actuator_profile,indent=2)+'\n')
    assert list(robot.joint_names) == manifest['joint_names']
    assert list(robot.body_names) == manifest['body_names']
    policy_cfg = load_cfg_from_registry('Tracking-Flat-G1-v0', 'rsl_rl_cfg_entry_point').policy.to_dict()
    policy_cfg.pop('class_name')
    actor = ActorCritic(160, 286, 29, **policy_cfg).to(args.device)
    norm = EmpiricalNormalization(shape=[160]).to(args.device)
    starts = torch.tensor([c['start_frame'] for c in cases], device=args.device, dtype=torch.long)
    full_steps = cmd.motion.time_step_total - 1 - starts
    requested = torch.tensor([c.get('steps') or int(full_steps[i]) for i, c in enumerate(cases)], device=args.device)
    requested = torch.minimum(requested, full_steps)
    assert bool((requested > 0).all())
    results = []
    sensor = env.scene['contact_forces']
    foot_sensor_ids = [sensor.body_names.index(s) for s in FOOT_NAMES]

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
                'target', 'torque_estimate', 'foot_contact_force', 'all_body_contact_force', 'live', 'frame']
        if args.record_observations:
            keys.append('pre_action_obs')
        traj = {k: [] for k in keys}
        substep_contacts = []
        physics_before = env.sim.current_time_step_index
        # Persistent Isaac buffers must remain writable on the next env.reset.
        # inference_mode can create cached inference tensors that reset mutates.
        with torch.no_grad():
            for step in range(int(requested.max())):
                actions = actor.act_inference(norm(obs))
                actions[~live] = 0.
                if not torch.isfinite(actions).all():
                    raise RuntimeError('Nonfinite action')
                env.action_manager.process_action(actions)
                subcontacts = []
                for _ in range(cfg.decimation):
                    env._sim_step_counter += 1
                    env.action_manager.apply_action()
                    env.scene.write_data_to_sim()
                    env.sim.step(render=False)
                    env.scene.update(dt=cfg.sim.dt)
                    if args.record_substep_contacts:subcontacts.append(sensor.data.net_forces_w[:,foot_sensor_ids].cpu().numpy().copy())
                if args.record_substep_contacts:substep_contacts.append(np.stack(subcontacts))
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
                    'all_body_contact_force': sensor.data.net_forces_w,
                    'live': live, 'frame': cmd.time_steps,
                }
                if args.record_observations:
                    fields['pre_action_obs'] = obs
                for key, value in fields.items():
                    traj[key].append(value.cpu().numpy().copy())
                live &= ~failed
                live &= lengths < requested
                obs = env.observation_manager.compute()['policy']
                if step % 250 == 0:
                    (dest / 'progress.json').write_text(json.dumps({'step':step,'live_cases':live.cpu().tolist(),'lengths':lengths.cpu().tolist(),'source_seconds':(cmd.time_steps.float()/50).cpu().tolist(),'wall_seconds':time.monotonic()-started},indent=2)+'\n')
                if not bool(live.any()):
                    break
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
                            initial_root_state=root0.cpu().numpy(), env_origins=env.scene.env_origins.cpu().numpy())
        if args.record_substep_contacts:
            np.savez_compressed(dest/'substep_contacts.npz',force=np.stack(substep_contacts),control_live=arrays['live'],control_end_frame=arrays['frame'],dt=np.array(cfg.sim.dt),foot_names=np.array(FOOT_NAMES))
        summary = {'label': entry['label'], 'checkpoint': str(checkpoint),
                   'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                   'reference': str(motion_path), 'reference_sha256': manifest['npz_sha256'],
                   'actual_module': whole_body_tracking.__file__, 'cases': records,
                   'checkpoint_loaded_in_fresh_process':not args.allow_env_reuse, 'auto_reset': False, 'active_reference_wrap': False, 'assistance': False,
                   'termination': 'original terms checked before reference advance',
                   'nominal_independent_processes': n==1, 'randomization': False, 'substep_contact_recorded':args.record_substep_contacts, 'collision_filters': filters,
                   'physics_substeps_per_environment': env.sim.current_time_step_index - physics_before,
                   'evaluation_decisions_including_inactive': len(traj['q']) * n,
                   'valid_case_decisions': int(lengths.sum()), 'ppo_updates': 0, 'optimizer_updates': 0,
                   'contact_sensor_body_names': list(sensor.body_names),
                    'additional_records_only_no_control_change': True,
                    'torque_estimate_note': 'Isaac implicit-drive estimate; not measured hardware/solver joint force',
                   'wall_seconds': time.monotonic() - started}
        summary['actuator_profile']=actuator_profile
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
