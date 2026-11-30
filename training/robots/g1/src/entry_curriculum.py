"""Full-motion coverage mixture; original adaptive sampler still supplies50%."""
import torch
from whole_body_tracking.tasks.tracking.mdp.commands import MotionCommand
class EntryAwareMotionCommand(MotionCommand):
 def _adaptive_sampling(self,env_ids):
  assert self.motion.time_step_total==7410
  super()._adaptive_sampling(env_ids)
  ids=torch.as_tensor(env_ids,device=self.device,dtype=torch.long);u=torch.rand(len(ids),device=self.device)
  old=u<.25;entry=(u>=.25)&(u<.40);tail=(u>=.40)&(u<.50)
  self.time_steps[ids[old]]=torch.randint(0,5750,(int(old.sum()),),device=self.device)
  self.time_steps[ids[entry]]=torch.randint(5750,6151,(int(entry.sum()),),device=self.device)
  self.time_steps[ids[tail]]=torch.randint(6600,7409,(int(tail.sum()),),device=self.device)
  if not hasattr(self,'n12_sampling_counts'):self.n12_sampling_counts=torch.zeros(4,device=self.device,dtype=torch.long)
  self.n12_sampling_counts+=torch.stack([old.sum(),entry.sum(),tail.sum(),(u>=.50).sum()])
