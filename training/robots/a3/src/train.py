"""A3 最后一轮 PPO 入口。

固定参考、物理和关节顺序。续训需要含优化器的 resume.pt 及两个训练输入表。
此入口产出 200 次更新时的候选权重。交付策略还需运行 finalize.py。
"""
from pathlib import Path
import argparse,sys,json,time,hashlib
D=Path(__file__).resolve().parent; R=D.parents[2]
OFF=R/'vendor/whole_body_tracking'
sys.path.insert(0,str(OFF/'source/whole_body_tracking'));sys.path.insert(1,str(D))
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser();p.add_argument('--anchor-scope',choices=['full','single_off'],default='full');p.add_argument('--reference',type=Path,default=D.parent/'target/motion.npz');p.add_argument('--retention-dataset',type=Path,default=D.parent/'training_inputs/CURRENT_REPLAY.npz');p.add_argument('--retention-weight',type=float,default=.1);p.add_argument('--preserve-exploration',action='store_true');p.add_argument('--warmstart',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--iterations',type=int,default=500);p.add_argument('--num-envs',type=int,default=2048);p.add_argument('--max-seconds',type=float,default=1800);p.add_argument('--noise-std',type=float,default=.35);p.add_argument('--normalizer-prior',type=int,default=1000000);p.add_argument('--seed',type=int,default=20261124);p.add_argument('--save-every',type=int,default=100);p.add_argument('--learning-rate',type=float,default=3e-4);p.add_argument('--schedule',choices=['adaptive','fixed'],default='adaptive');p.add_argument('--reward-profile',choices=['base','lift','precision','precision_support','precision_landmarks'],default='base');p.add_argument('--resume-optimizer',action='store_true');p.add_argument('--sampling-profile',choices=['full','bridge','tail','prefix','reached'],default='full')
AppLauncher.add_app_launcher_args(p);args=p.parse_args();assert 0<args.iterations<=800
args.output.mkdir(exist_ok=False);launcher=AppLauncher(args);app=launcher.app;env=None
try:
 import torch,numpy as np
 from isaaclab.envs import ManagerBasedRLEnv
 from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
 from isaaclab.managers import TerminationTermCfg
 from isaaclab.utils.io import dump_yaml
 from whole_body_tracking.tasks.tracking.config.g1.agents.rsl_rl_ppo_cfg import G1FlatPPORunnerCfg
 from whole_body_tracking.utils.my_on_policy_runner import MotionOnPolicyRunner
 from a3_config import tracking_cfg,audit_filters
 from actuator_profile import apply,audit
 from full_curriculum import IntegratedCommand as SupportCommand,window_end
 if args.sampling_profile=='reached':
  from reached_curriculum import ReachedCommand as SupportCommand
 from support_rewards import install
 from quality_rewards_C import install as install_quality
 torch.set_num_threads(4);torch.manual_seed(args.seed);np.random.seed(args.seed)
 torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
 ref=args.reference;mf=json.loads(ref.with_suffix('.manifest.json').read_text());assert hashlib.sha256(ref.read_bytes()).hexdigest()==mf['npz_sha256']
 cfg=tracking_cfg(ref,args.num_envs,args.seed,False);cfg.sim.device=args.device
 # Nominal skill stage: no initial pose, velocity, physics or observation disturbances.
 cfg.commands.motion.class_type=SupportCommand;cfg.commands.motion.support_sampling_profile=args.sampling_profile;cfg.commands.motion.debug_vis=False
 cfg.commands.motion.pose_range={};cfg.commands.motion.velocity_range={};cfg.commands.motion.joint_position_range=(0.,0.)
 cfg.terminations.support_window_end=TerminationTermCfg(func=window_end,time_out=True)
 cfg.episode_length_s=float(mf['seconds'])+2.;apply(cfg,1.2);install(cfg,args.reward_profile);install_quality(cfg)
 cfg.rewards.a3_anchor_xy_dense.params['single_off']=args.anchor_scope=='single_off'
 env=RslRlVecEnvWrapper(ManagerBasedRLEnv(cfg=cfg));filters=audit_filters();robot=env.unwrapped.scene['robot']
 assert list(robot.joint_names)==mf['joint_names']
 (args.output/'ACTUATOR_PROFILE.json').write_text(json.dumps(audit(robot,1.2),indent=2)+'\n')
 agent=G1FlatPPORunnerCfg();agent.device=args.device;agent.seed=args.seed;agent.logger='tensorboard';agent.algorithm.num_mini_batches=2;agent.algorithm.learning_rate=args.learning_rate;agent.algorithm.schedule=args.schedule;agent.save_interval=10000000;agent.max_iterations=args.iterations
 dump_yaml(str(args.output/'env.yaml'),cfg);dump_yaml(str(args.output/'agent.yaml'),agent)
 started=time.monotonic();counts={'ppo_updates':0,'optimizer_updates':0,'training_decisions':0};occupancy=torch.zeros((mf['frames']-1)//10+1,device=args.device,dtype=torch.long)
 base_step=env.step
 def counted_step(actions):
  cmd=env.unwrapped.command_manager.get_term('motion');occupancy.add_(torch.bincount((cmd.time_steps//10).clamp(0,len(occupancy)-1),minlength=len(occupancy)))
  return base_step(actions)
 env.step=counted_step
 class BudgetReached(Exception): pass
 class Runner(MotionOnPolicyRunner):
  def save(self,path,infos=None):
   info={'learning_rate':self.alg.learning_rate,'counters':counts.copy(),'scope':[0.,148.18],'optimizer_renewed':not args.resume_optimizer}
   if hasattr(self,'_restriction_audit'):
    audit=self._restriction_audit();(args.output/'RESTRICTION.json').write_text(json.dumps(audit,indent=2)+'\n')
   return super().save(path,info)
  def log(self,locs,*a,**kw):
   counts['ppo_updates']+=1;counts['training_decisions']+=args.num_envs*self.num_steps_per_env
   record={'seconds':time.monotonic()-started,**counts,'mean_reward':float(np.mean(locs['rewbuffer']))if locs['rewbuffer']else None,'mean_episode_steps':float(np.mean(locs['lenbuffer']))if locs['lenbuffer']else None,'learning_rate':self.alg.learning_rate,'std_min':float(self.alg.policy.std.min()),'std_max':float(self.alg.policy.std.max())}
   if hasattr(self,'_retention_losses')and self._retention_losses:
    record['retention_action_mse']=float(np.mean(self._retention_losses));self._retention_losses.clear()
   with (args.output/'progress.jsonl').open('a')as f:f.write(json.dumps(record)+'\n')
   if not all(torch.isfinite(x).all()for x in self.alg.policy.parameters()):raise RuntimeError('Nonfinite network')
   super().log(locs,*a,**kw)
   if counts['ppo_updates']%args.save_every==0:
    self.save(str(args.output/f"ppo_{counts['ppo_updates']:04d}.pt"))
    cmd=env.unwrapped.command_manager.get_term('motion');(args.output/'coverage.json').write_text(json.dumps({'source_bin_width_seconds':.2,'occupancy':occupancy.cpu().tolist(),'starts':cmd.start_histogram.cpu().tolist(),'reached_state_resets':getattr(cmd,'reached_state_resets',0)},indent=2)+'\n')
   if time.monotonic()-started>args.max_seconds:raise BudgetReached('wall_time_boundary')
   if counts['ppo_updates']%args.save_every==0 and (args.output/'STOP_AT_CHECKPOINT').exists():raise BudgetReached('requested_checkpoint_boundary')
 runner=Runner(env,agent.to_dict(),log_dir=str(args.output),device=args.device,registry_name=None);runner.logger_type='tensorboard'
 runner.load(str(args.warmstart),load_optimizer=args.resume_optimizer);runner.current_learning_iteration=0
 runner.alg.learning_rate=args.learning_rate
 for group in runner.alg.optimizer.param_groups:group['lr']=args.learning_rate
 prior={}
 for key,norm in [('actor',runner.obs_normalizer),('critic',runner.privileged_obs_normalizer)]:
  prior[key]=int(norm.count)
  if args.normalizer_prior>0:norm.count.fill_(args.normalizer_prior)
 with torch.no_grad():
  if not args.resume_optimizer and not args.preserve_exploration:runner.alg.policy.std.fill_(args.noise_std)
 from restricted_actor import install as restrict_actor
 restrict_actor(runner,args.output)
 if args.retention_weight>0:
  from expert_retention_C import install as install_retention
  install_retention(runner,args.retention_weight,args.output,args.retention_dataset)
 runner.alg.optimizer.register_step_post_hook(lambda *_:counts.__setitem__('optimizer_updates',counts['optimizer_updates']+1))
 (args.output/'provenance.json').write_text(json.dumps({'warmstart':str(args.warmstart),'warmstart_sha256':hashlib.sha256(args.warmstart.read_bytes()).hexdigest(),'reference_path':str(ref),'reference_sha256':mf['npz_sha256'],'scope_seconds':[0.,148.18],'actor_critic_weights_loaded':True,'optimizer_loaded':args.resume_optimizer,'exploration_std_reset':not args.resume_optimizer and not args.preserve_exploration,'retention_weight':args.retention_weight,'initial_exploration_std_absolute':args.noise_std,'initial_learning_rate':args.learning_rate,'schedule':args.schedule,'reward_profile':args.reward_profile,'normalizer_old_counts':prior,'normalizer_prior':args.normalizer_prior,'normalizer_initial_mean_variance_preserved':True,'nominal_training':True,'sampling_profile':args.sampling_profile,'anchor_scope':args.anchor_scope,'no_assistance':True,'all_original_termination_terms_retained':True,'num_envs':args.num_envs,'seed':args.seed,'new_reward_profile':args.reward_profile,'quality_extension':'C_restricted_features_phase_protection','retention_scope':'lower15 except standing knees, all29 on115-135','original_joint_position_action_scale_preserved':True},indent=2)+'\n')
 runner.save(str(args.output/'initial.pt'));reason='iteration_budget_completed'
 try:runner.learn(num_learning_iterations=args.iterations,init_at_random_ep_len=False)
 except BudgetReached as exc:reason=str(exc)
 runner.save(str(args.output/'final.pt'))
 (args.output/'result.json').write_text(json.dumps({'stop_reason':reason,**counts,'wall_seconds':time.monotonic()-started},indent=2)+'\n')
 if runner.writer:runner.writer.close()
 print('TRAINING_COMPLETE',counts,flush=True)
except BaseException:
 import traceback
 (args.output/'error.txt').write_text(traceback.format_exc());raise
finally:
 if env is not None:env.close()
 from isaaclab.sim import SimulationContext
 SimulationContext.clear_instance();app.close(wait_for_replicator=False)
