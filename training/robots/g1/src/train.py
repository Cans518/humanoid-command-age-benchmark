#!/usr/bin/env python3
"""G1 F1000 最后一轮 PPO 入口。

使用随包附带的 G1 USD、50 Hz 目标、含优化器和采样状态的 resume.pt。
按固定顺序叠加最后一轮的奖励选项；复跑输出 added_000125.pt。
"""
# Training orchestration based on the BSD-3-Clause Isaac Lab template and
# the locked BeyondMimic scripts/rsl_rl/train.py; upstream stays unchanged.
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--motion-file", required=True, type=Path)
parser.add_argument("--output-dir", required=True, type=Path)
parser.add_argument("--iterations", required=True, type=int)
parser.add_argument("--num-envs", required=True, type=int)
parser.add_argument("--seed", type=int, default=20261020)
parser.add_argument("--resume", type=Path)
parser.add_argument("--reset-sampling-for-extension", action="store_true",
                    help="Explicitly reset failure bins when extending the motion length")
parser.add_argument("--num-mini-batches", type=int, default=4)
parser.add_argument("--save-interval", type=int, default=200)
parser.add_argument("--export-milestones", action="store_true", help="Export fixed checkpoints for CPU feedback; no learning changes")
parser.add_argument("--max-seconds", type=float, default=7200)
parser.add_argument("--leg-profile", choices=["official", "feet-position-only", "feet-position-contact", "leg-body-position", "leg-and-feet-position"], default="official")
parser.add_argument("--pose-objective", action="store_true")
parser.add_argument("--upper-position-objective", action="store_true", help="Focused official relative-body-position reward for elbows and wrists")
parser.add_argument("--quality-profile", action="append", choices=["upper-pose","long-rollout","landing-recovery","steady-support","core-upper-pose","core-upper-light","steady-support-mild"], default=[], help="Explicit additive N13 quality objective; repeated profiles preserve earlier approved objectives")
parser.add_argument("--stability-profile", choices=["none", "twist", "soft-joint", "anchored-twist", "soft-wide", "wide-anchor", "soft-stance", "broad-stance", "rate-3", "rate-huber", "rate-huber2", "rate-force", "rate-angular", "sole-velocity", "sole-drift", "sole-balanced", "contact-load", "contact-com", "contact-balance", "contact-balance-entry"], default="none")
parser.add_argument("--entry-curriculum", action="store_true")
parser.add_argument("--balance-observation", action="store_true")
parser.add_argument("--scope-approved-rewards", action="store_true", help="Use approved N06 ordinary-phase rewards and accepted N11 single-support rewards")
parser.add_argument("--push-scale", type=float, default=1., help="Training-only periodic velocity perturbation curriculum; no physics/reset/assessment changes")
parser.add_argument("--sample-noise-scale", type=float, default=1., help="Explicit rescaling of stochastic sampling std only; deterministic actor unchanged at initialization")
parser.add_argument("--support-refinement", choices=["none","flat-foot","damped-center","damped-center-height","damped-center-rate","damped-center-rate-height","balanced-landing","transition-support","transition-flat","height-recovery"], default="none")
parser.add_argument("--robot-source", choices=["cached-usd", "urdf"], default="cached-usd")
parser.add_argument("--task", choices=["Tracking-Flat-G1-v0", "Tracking-Flat-G1-Wo-State-Estimation-v0"],
                    default="Tracking-Flat-G1-v0")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.iterations <= 0 or args.num_envs <= 0:
    parser.error("Positive explicit iterations and environment count are required")
if not 0. <= args.push_scale <= 1.:
    parser.error("push-scale must lie in [0,1]")
args.motion_file = args.motion_file.resolve(strict=True)
manifest_path = args.motion_file.with_suffix(".manifest.json")
if not manifest_path.exists():
    parser.error("Reference requires its ordering/SHA manifest; prepare it with prepare_motion_local.py")
motion_manifest = json.loads(manifest_path.read_text())
if motion_manifest.get("npz_sha256") != hashlib.sha256(args.motion_file.read_bytes()).hexdigest():
    parser.error("Reference SHA does not match its manifest")
if motion_manifest.get("output_fps") != 50:
    parser.error("The selected standard 50 Hz tasks require a 50 Hz reference")
args.output_dir = args.output_dir.resolve()
if args.output_dir.exists():
    parser.error("Output directory already exists; use a new run directory")
root = Path(__file__).resolve().parents[3]
official = root / "vendor/whole_body_tracking"
sys.path.insert(0, str(official / "source/whole_body_tracking"))
sys.path.insert(1, str(root / "tools"))
args.output_dir.mkdir(parents=True)
shutil.copy2(Path(__file__).resolve(), args.output_dir / "train_entry_snapshot.py")
shutil.copy2(root / "SOURCE_LOCK.json", args.output_dir / "SOURCE_LOCK.json")
(args.output_dir / "local_entry_arguments.json").write_text(json.dumps(
    {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, indent=2) + "\n")
launcher = AppLauncher(args)
app = launcher.app
env = None
try:
    import gymnasium as gym
    import torch
    import whole_body_tracking.tasks  # Register the unmodified upstream environments.
    from isaaclab.utils.io import dump_yaml
    from isaaclab_tasks.utils import load_cfg_from_registry
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from whole_body_tracking.utils.my_on_policy_runner import MotionOnPolicyRunner
    from whole_body_tracking.utils.exporter import attach_onnx_metadata, export_motion_policy_as_onnx

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(4)
    env_cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
    agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = agent_cfg.seed = args.seed
    env_cfg.sim.device = agent_cfg.device = args.device
    env_cfg.commands.motion.motion_file = str(args.motion_file)
    if args.push_scale != 1.:
        event=env_cfg.events.push_robot
        before={k:list(v) for k,v in event.params['velocity_range'].items()}
        if args.push_scale==0.:
            env_cfg.events.push_robot=None
        else:
            event.params['velocity_range']={k:tuple(float(x)*args.push_scale for x in v)for k,v in before.items()}
        (args.output_dir/'disturbance_adjustment.json').write_text(json.dumps({'periodic_push_scale':args.push_scale,'original_velocity_ranges':before,'original_interval_s':list(event.interval_range_s),'new_velocity_ranges':None if args.push_scale==0 else event.params['velocity_range'],'reset_pose_and_velocity_ranges_unchanged':True,'physics_and_reference_unchanged':True,'assessment_cases_unchanged':True},indent=2)+'\n')
    if args.leg_profile in ("feet-position-only", "feet-position-contact", "leg-body-position", "leg-and-feet-position"):
        from isaaclab.managers import RewardTermCfg
        from whole_body_tracking.tasks.tracking import mdp
        focused_bodies = ["left_ankle_roll_link", "right_ankle_roll_link"]
        if args.leg_profile in ("leg-body-position", "leg-and-feet-position"):
            focused_bodies += ["left_knee_link", "right_knee_link"]
        env_cfg.rewards.motion_leg_position = RewardTermCfg(
            func=mdp.motion_relative_body_position_error_exp, weight=1.,
            params={"command_name": "motion", "std": .12,
                    "body_names": focused_bodies})
        if args.leg_profile == "leg-and-feet-position":
            env_cfg.rewards.motion_feet_precision = RewardTermCfg(
                func=mdp.motion_relative_body_position_error_exp, weight=.5,
                params={"command_name": "motion", "std": .10,
                        "body_names": ["left_ankle_roll_link", "right_ankle_roll_link"]})
        if args.leg_profile == "feet-position-contact":
            import numpy as np
            contact_table = torch.tensor(np.load(args.motion_file)["planned_contact"], dtype=torch.float32, device=args.device)
            def contact_phase_match(env, command_name):
                command = env.command_manager.get_term(command_name)
                sensor = env.scene["contact_forces"]
                ids = [sensor.body_names.index(s+"_ankle_roll_link") for s in ["left", "right"]]
                loaded = (sensor.data.net_forces_w[:, ids, 2] > 20.).float()
                return 1. - (loaded - contact_table[command.time_steps]).abs().mean(-1)
            env_cfg.rewards.motion_feet_contact = RewardTermCfg(
                func=contact_phase_match, weight=.3, params={"command_name": "motion"})

    if args.upper_position_objective:
        from isaaclab.managers import RewardTermCfg
        from whole_body_tracking.tasks.tracking import mdp
        env_cfg.rewards.motion_upper_position = RewardTermCfg(
            func=mdp.motion_relative_body_position_error_exp, weight=1.,
            params={'command_name':'motion','std':.18,
                    'body_names':['left_elbow_link','right_elbow_link','left_wrist_yaw_link','right_wrist_yaw_link']})

    pose_controller = None
    if args.pose_objective:
        from rewards_adaptive import install_leg_rewards
        pose_controller = install_leg_rewards(env_cfg)

    if args.stability_profile != "none":
        from rewards_stability import install_stability_rewards
        install_stability_rewards(env_cfg, args.stability_profile)

    if args.entry_curriculum:
        from entry_curriculum import EntryAwareMotionCommand
        env_cfg.commands.motion.class_type = EntryAwareMotionCommand

    if args.support_refinement != "none":
        from rewards_refinement import install as install_refinement
        install_refinement(env_cfg,args.support_refinement)

    if args.scope_approved_rewards:
        from rewards_full_scope import install as install_full_scope
        install_full_scope(env_cfg)

    if args.quality_profile:
        from rewards_quality import install as install_quality
        for quality_profile in args.quality_profile:
            install_quality(env_cfg,quality_profile)

    if args.balance_observation:
        from balance_observation import install as install_balance_observation
        from balance_policy import ActorCriticBalance
        import rsl_rl.runners.on_policy_runner as runner_module
        install_balance_observation(env_cfg)
        runner_module.ActorCriticBalance=ActorCriticBalance
        agent_cfg.policy.class_name='ActorCriticBalance'

    if args.robot_source == "cached-usd":
        from compiled_robot import apply_compiled_spawn
        apply_compiled_spawn(env_cfg.scene.robot)
    agent_cfg.max_iterations = args.iterations
    agent_cfg.logger = "tensorboard"
    agent_cfg.save_interval = 1000000000
    agent_cfg.algorithm.num_mini_batches = args.num_mini_batches
    import whole_body_tracking
    assert str(official) in whole_body_tracking.__file__, whole_body_tracking.__file__
    (args.output_dir / "actual_import.json").write_text(json.dumps({"module": whole_body_tracking.__file__, "git_commit": "cd65172032893724b445448818c34165846d847d", "controlled_change": "N13 full quality optimization; additive quality profiles explicitly recorded; physics/upstream unchanged", "leg_profile": args.leg_profile, "stability_profile": args.stability_profile}, indent=2)+"\n")
    counters = {"ppo_updates": 0, "optimizer_updates": 0, "training_decisions": 0}
    initial_counters = counters.copy()
    started = time.monotonic()

    class BudgetReached(Exception):
        pass

    class LocalMotionRunner(MotionOnPolicyRunner):
        def log(self, locs, *a, **kw):
            counters["ppo_updates"] += 1
            counters["training_decisions"] += self.num_steps_per_env * self.env.num_envs
            record = {**counters, "iteration_zero_based": locs["it"],
                      "wall_seconds": time.monotonic() - started,
                      "collection_seconds": locs["collection_time"], "learn_seconds": locs["learn_time"],
                      "learning_rate": self.alg.learning_rate,
                      "policy_std_mean": float(self.alg.policy.std.mean()),
                      "mini_batch_size": self.env.num_envs * self.num_steps_per_env // args.num_mini_batches,
                      "loss": {k: float(v) for k, v in locs["loss_dict"].items()},
                      "mean_episode_steps": sum(locs["lenbuffer"])/len(locs["lenbuffer"]) if locs["lenbuffer"] else None}
            with (args.output_dir / "progress.jsonl").open("a") as f:
                f.write(json.dumps(record) + "\n")
            if not all(torch.isfinite(p).all() for p in self.alg.policy.parameters()):
                raise RuntimeError("Nonfinite policy parameters")
            if pose_controller is not None:
                stats = pose_controller.end_iteration()
                with (args.output_dir / "leg_reward_feedback.jsonl").open("a") as f:
                    f.write(json.dumps({"added_ppo": counters["ppo_updates"]-initial_counters["ppo_updates"], **stats})+"\n")
            motion_cmd=self.env.unwrapped.command_manager.get_term("motion")
            if hasattr(motion_cmd,"n12_sampling_counts"):
                with (args.output_dir/"entry_sampling_progress.jsonl").open("a") as out:
                    out.write(json.dumps({"added_ppo":counters["ppo_updates"]-initial_counters["ppo_updates"],"counts_prefix_entry_tail_adaptive":motion_cmd.n12_sampling_counts.cpu().tolist(),"original_sampling_metrics_describe_adaptive_component_only":True})+"\n")
            super().log(locs, *a, **kw)
            added = counters["ppo_updates"] - initial_counters["ppo_updates"]
            if added % args.save_interval == 0:
                self.save(str(args.output_dir / f"added_{added:06d}.pt"))
            if time.monotonic() - started > args.max_seconds:
                raise BudgetReached()

        def save(self, path, infos=None):
            cmd = self.env.unwrapped.command_manager.get_term("motion")
            info = {"local_counters": counters.copy(), "bin_failed_count": cmd.bin_failed_count,
                    "learning_rate": self.alg.learning_rate, "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all(), "resets_simulation_on_resume": True}
            if args.balance_observation:
                info['balance_observation_version']='link-origin-relative-xy-vxy-v1'
            if pose_controller is not None:
                info["leg_reward_controller"] = pose_controller.state_dict()
            super().save(path, info)
            # Official exporter; local output also works when logger != wandb.
            checkpoint = Path(path)
            if checkpoint.stem != "final" and not (args.export_milestones and checkpoint.stem.startswith("added_")):
                return
            output = checkpoint.parent / (checkpoint.stem + "_export")
            export_motion_policy_as_onnx(self.env.unwrapped, self.alg.policy,
                                         normalizer=self.obs_normalizer, path=str(output))
            attach_onnx_metadata(self.env.unwrapped, "local/" + args.output_dir.name, str(output))

    env = RslRlVecEnvWrapper(gym.make(args.task, cfg=env_cfg))
    if pose_controller is not None:
        for group in pose_controller.spec:
            active = env.unwrapped.reward_manager.get_term_cfg("motion_"+group)
            assert active.func.__self__ is pose_controller
    if args.balance_observation:
        assert env.unwrapped.observation_manager.active_terms['policy'][-1]=='balance_state'
    robot = env.unwrapped.scene["robot"]
    if list(robot.joint_names) != motion_manifest["joint_names"] or list(robot.body_names) != motion_manifest["body_names"]:
        raise ValueError("Reference joint/body order differs from the actual official robot; no PPO started")
    dump_yaml(str(args.output_dir / "env.yaml"), env_cfg)
    dump_yaml(str(args.output_dir / "agent.yaml"), agent_cfg)
    runner = LocalMotionRunner(env, agent_cfg.to_dict(), log_dir=str(args.output_dir),
                               device=agent_cfg.device, registry_name=None)
    runner.logger_type = "tensorboard"
    if args.resume:
        info = runner.load(str(args.resume.resolve(strict=True)))
        if pose_controller is not None and "leg_reward_controller" in info:
            pose_controller.load_state_dict(info["leg_reward_controller"])
        counters.update(info["local_counters"])
        initial_counters = counters.copy()
        runner.current_learning_iteration = counters["ppo_updates"]
        runner.alg.learning_rate = info["learning_rate"]
        bins = env.unwrapped.command_manager.get_term("motion").bin_failed_count
        previous_bins = info["bin_failed_count"]
        if args.reset_sampling_for_extension:
            assert bins.shape != previous_bins.shape, "Explicit reset only for changed motion length"
            bins.zero_()
        else:
            assert bins.shape == previous_bins.shape, "Motion length changed; explicit sampling reset required"
            bins.copy_(previous_bins)
        (args.output_dir / "sampling_transfer.json").write_text(json.dumps({
            "previous_bins": len(previous_bins), "current_bins": len(bins),
            "reset_to_uniform": args.reset_sampling_for_extension,
            "reason": "Selected segment length change uses fresh official failure histogram; learning rule unchanged"
                      if args.reset_sampling_for_extension else "Same-length histogram restored",
        }, indent=2) + "\n")
        torch.set_rng_state(info["torch_rng"].cpu())
        torch.cuda.set_rng_state_all(info["cuda_rng"])
    if args.sample_noise_scale != 1.:
        assert 0.25 <= args.sample_noise_scale < 1. and args.resume
        before=runner.alg.policy.std.detach().clone()
        with torch.no_grad():runner.alg.policy.std.mul_(args.sample_noise_scale)
        (args.output_dir/'sampling_noise_adjustment.json').write_text(json.dumps({
            'scale':args.sample_noise_scale,'before_std':before.cpu().tolist(),
            'after_std':runner.alg.policy.std.detach().cpu().tolist(),
            'deterministic_actor_critic_and_normalizers_unchanged':True,
            'optimizer_state_restored_without_reset':True,
            'note':'Explicit change to training sampling distribution, not evaluation actions or simulator.'},indent=2)+'\n')
    def count_optimizer_step(*_):
        counters["optimizer_updates"] += 1
    hook = runner.alg.optimizer.register_step_post_hook(count_optimizer_step)
    runner.add_git_repo_to_log(str(official / "scripts/rsl_rl/train.py"))
    runner.save(str(args.output_dir / "initial.pt"))
    initial_physics_index = env.unwrapped.sim.current_time_step_index
    reason = "iteration_budget_completed"
    try:
        runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=True)
    except BudgetReached:
        reason = "wall_time_boundary"
    runner.save(str(args.output_dir / "final.pt"))
    report = {"stop_reason": reason, "cumulative": counters,
              "this_process": {k: counters[k]-initial_counters[k] for k in counters},
              "num_envs": args.num_envs, "wall_seconds": time.monotonic()-started,
              "physics_index_before_learning": initial_physics_index,
              "physics_index_after_learning": env.unwrapped.sim.current_time_step_index,
              "vector_steps_before_initialization_count_not_in_learning": initial_physics_index,
              "cuda_peak_allocated_mib": torch.cuda.max_memory_allocated()/1024**2,
              "cuda_peak_reserved_mib": torch.cuda.max_memory_reserved()/1024**2,
              "resumed": bool(args.resume), "simulation_state_restored": False,
              "note": "Restore actor/critic/optimizer/normalizers/LR/Torch RNG; adaptive-bin transfer explicitly recorded in sampling_transfer.json. New randomized simulation scene, not byte-continuous resume."}
    (args.output_dir / "training_result.json").write_text(json.dumps(report, indent=2)+"\n")
    if runner.writer:
        runner.writer.close()
    print("TRAINING_RESULT="+json.dumps(report), flush=True)
except BaseException:
    import traceback
    detail = traceback.format_exc()
    (args.output_dir / "error.txt").write_text(detail)
    print(detail, flush=True)
    raise
finally:
    if env is not None:
        env.close()
    from isaaclab.sim import SimulationContext
    SimulationContext.clear_instance()
    app.close(wait_for_replicator=False)
