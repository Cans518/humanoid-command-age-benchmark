"""Training restriction; inference is the unchanged original 160->512->256->128->29 actor."""
import torch,json

def install(runner,output):
 actor=runner.alg.policy.actor;last=actor[-1];rows=[9,10,11,12,15,16,19,20,21,22,23,24,25,26,27,28]
 mask=torch.zeros(29,device=runner.device,dtype=torch.bool);mask[rows]=True
 for p in actor[:-1].parameters():p.requires_grad_(False)
 runner.alg.policy.std.requires_grad_(False)
 frozen={n:p.detach().clone()for n,p in actor.named_parameters()if not p.requires_grad};oldw=last.weight.detach().clone();oldb=last.bias.detach().clone();oldstd=runner.alg.policy.std.detach().clone()
 last.weight.register_hook(lambda g:g*mask[:,None]);last.bias.register_hook(lambda g:g*mask)
 # Zero history for frozen rows; a zero gradient alone would retain old Adam momentum.
 def restore(opt,*_):
  with torch.no_grad():
   last.weight[~mask]=oldw[~mask];last.bias[~mask]=oldb[~mask]
   for p in [last.weight,last.bias]:
    for v in opt.state.get(p,{}).values():
     if isinstance(v,torch.Tensor)and v.shape==p.shape:v[~mask]=0
 restore(runner.alg.optimizer);runner._restrict_handle=runner.alg.optimizer.register_step_post_hook(restore)
 def audit():
  errors={n:float((p.detach()-frozen[n]).abs().max())for n,p in actor.named_parameters()if n in frozen};errors.update(frozen_output_weights=float((last.weight[~mask]-oldw[~mask]).abs().max()),frozen_output_bias=float((last.bias[~mask]-oldb[~mask]).abs().max()),frozen_exploration_std=float((runner.alg.policy.std-oldstd).abs().max()))
  assert max(errors.values())==0.,errors
  return {'trainable_output_indices':rows,'frozen_output_indices':torch.where(~mask)[0].cpu().tolist(),'frozen_parameter_max_abs_changes':errors,'actor_architecture_unchanged':True,'actor_feature_extractor_frozen':True,'critic_trainable':True,'frozen_Adam_history_zeroed':True,'frozen_rows_restored_after_each_step':True,'normalizers_already_frozen_by_1e8_until':True,'scope':'function weights fixed; actual lower actions may react to changed observations'}
 runner._restriction_audit=audit;(output/'RESTRICTION.json').write_text(json.dumps(audit(),indent=2)+'\n')
