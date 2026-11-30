"""Full-action reference-state starts; each rollout remains one continuous physical policy."""
import torch
from whole_body_tracking.tasks.tracking.mdp.commands import MotionCommand
class IntegratedCommand(MotionCommand):
 def _adaptive_sampling(self,env_ids):
  super()._adaptive_sampling(env_ids)
  ids=torch.as_tensor(env_ids,device=self.device,dtype=torch.long);role=ids%20;end=self.motion.time_step_total-1
  starts=self.time_steps[ids].clone()
  def random(mask,lo,hi):
   n=int(mask.sum())
   if n:starts[mask]=torch.randint(int(lo*50),min(int(hi*50),end-25),(n,),device=self.device)
  starts[role<4]=0
  random((role>=4)&(role<8),0,115)
  random((role>=8)&(role<11),58,78)
  starts[role==11]=5500;starts[role==12]=5750;starts[role==13]=6000
  random(role==14,115,123.46);starts[role==15]=6173
  random((role>=16)&(role<18),123.46,129.2)
  random(role==18,129.2,135);random(role==19,135,end/50-.5)
  mode=getattr(self.cfg,'support_sampling_profile','full')
  if mode=='bridge':
   starts[role<2]=0
   random((role>=2)&(role<6),0,115)
   starts[(role>=6)&(role<10)]=5750
   random((role>=10)&(role<14),115,123.46)
  elif mode=='tail':
   random((role>=6)&(role<12),132,end/50-.5)
  elif mode=='prefix':
   random((role>=4)&(role<14),0,120)
  self.time_steps[ids]=starts
  if not hasattr(self,'start_histogram'):self.start_histogram=torch.zeros((end//10)+1,device=self.device,dtype=torch.long)
  self.start_histogram+=torch.bincount(starts//10,minlength=len(self.start_histogram))
def window_end(env,command_name='motion'):
 cmd=env.command_manager.get_term(command_name)
 return cmd.time_steps>=cmd.motion.time_step_total-1
