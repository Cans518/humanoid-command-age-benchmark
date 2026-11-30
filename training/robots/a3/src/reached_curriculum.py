"""A3 训练起点课程。起点池保存已经实际到达的入口状态，供训练重置时初始化。"""
from pathlib import Path
import hashlib,json,numpy as np,torch
from full_curriculum import IntegratedCommand
D=Path(__file__).resolve().parent
class ReachedCommand(IntegratedCommand):
 def _resample_command(self,env_ids):
  super()._resample_command(env_ids)
  ids=torch.as_tensor(env_ids,device=self.device,dtype=torch.long);roles=ids%20;mask=(roles>=6)&(roles<12);take=ids[mask]
  if not len(take):return
  if not hasattr(self,'_entry_pool'):
   path=D.parent/'training_inputs/ENTRY_STATES_D150.npz';meta=json.loads(path.with_suffix('.json').read_text());assert hashlib.sha256(path.read_bytes()).hexdigest()==meta['sha256'];z=np.load(path);self._entry_pool={k:torch.as_tensor(z[k],device=self.device)for k in z.files};self._entry_groups=[torch.where(self._entry_pool['group']==g)[0]for g in [0,1,2]];self.reached_state_resets=0
  ix=torch.zeros(len(take),device=self.device,dtype=torch.long);group=((roles[mask]-6)//2)
  for g,bank in enumerate(self._entry_groups):
   mm=group==g;ix[mm]=bank[torch.randint(len(bank),(int(mm.sum()),),device=self.device)]
  pool=self._entry_pool;old=self.time_steps[take].clone();self.time_steps[take]=pool['frame'][ix];self.start_histogram+=torch.bincount(self.time_steps[take]//10,minlength=len(self.start_histogram))-torch.bincount(old//10,minlength=len(self.start_histogram))
  root=pool['root_state'][ix].clone();root[:,:3]+=self._env.scene.env_origins[take]
  self.robot.write_joint_state_to_sim(pool['q'][ix],pool['dq'][ix],env_ids=take);self.robot.write_root_state_to_sim(root,env_ids=take)
  am=self._env.action_manager;am.action[take]=pool['last_action'][ix];am.prev_action[take]=pool['last_action'][ix];term=am.get_term('joint_pos');term.raw_actions[take]=pool['last_action'][ix];term.processed_actions[take]=pool['processed_target'][ix];self.robot.set_joint_position_target(pool['processed_target'][ix],env_ids=take);self.reached_state_resets+=len(take)
