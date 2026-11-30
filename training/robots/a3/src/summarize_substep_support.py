"""统计 A3 单脚核心区间的 200 Hz 接触。输入来自 evaluate.py 的逐子步记录。"""
from pathlib import Path
import argparse,json,numpy as np
p=argparse.ArgumentParser();p.add_argument('evaluation',type=Path);a=p.parse_args();z=np.load(a.evaluation/'substep_contacts.npz');res=json.loads((a.evaluation/'result.json').read_text());force=z['force'];T,K,N,_,_=force.shape;dt=float(z['dt']);end=z['control_end_frame'];live=z['control_live'];out=[]
def longest(mask):
 v=np.r_[False,mask,False].astype(int);d=np.diff(v);starts=np.where(d==1)[0];ends=np.where(d==-1)[0];return float(np.max(ends-starts)*dt)if len(starts)else 0.
for j,c in enumerate(res['cases']):
 f=(end[:,j,None]-(K-1-np.arange(K))[None]/K).reshape(-1);mask=np.repeat(live[:,j],K)&(f>=6173)&(f<6460);r={'case':c['name'],'completed_whole_motion':c['completed_whole_motion'],'frequency_hz':1/dt,'core_samples':int(mask.sum()),'core_seconds':float(mask.sum()*dt)}
 if mask.any():
  F=force[:,:,j,:,2].reshape(-1,2)[mask];rr=F[:,1];r.update(right_contact_fraction_Fz_gt100N=float(np.mean(rr>100)),right_below100N_max_continuous_seconds=longest(rr<=100),right_below30N_max_continuous_seconds=longest(rr<30),right_force_mean_N=float(rr.mean()),right_force_CV=float(rr.std()/max(1e-9,rr.mean())),right_force_p01_N=float(np.quantile(rr,.01)),left_unloaded_fraction_Fz_lt30N=float(np.mean(F[:,0]<30)))
 out.append(r)
(a.evaluation/'support_200hz.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
