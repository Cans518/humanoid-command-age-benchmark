"""Frozen native trajectories, absolute-time and upstream torso/yaw-aligned metrics."""
import argparse,json
from pathlib import Path
import numpy as np
from kinematics import LINKS,origin
from scipy.spatial.transform import Rotation as Rot
SELECTED=['pelvis_link','left_hip_roll_Link','left_knee_Link','left_ankle_roll_Link','right_hip_roll_Link','right_knee_Link','right_ankle_roll_Link','torso_Link','left_shoulder_roll_Link','left_elbow_Link','left_wrist_yaw_Link','right_shoulder_roll_Link','right_elbow_Link','right_wrist_yaw_Link']
def rotation(q):return Rot.from_quat(q[..., [1,2,3,0]])
def analyze(path):
 archive=np.load(path/'trajectory.npz');t={k:archive[k]for k in ['live','frame','body_pos','body_quat','body_vel']};archive.close();res=json.loads((path/'result.json').read_text());ref=np.load(res['reference']);mf=json.loads(Path(res['reference']).with_suffix('.manifest.json').read_text());refids=[mf['body_names'].index(x)for x in SELECTED];out=[]
 for j,c in enumerate(res['cases']):
  valid=np.flatnonzero(t['live'][:,j]);f=t['frame'][valid,j].astype(int);p=t['body_pos'][valid,j];q=t['body_quat'][valid,j];rp=ref['body_pos_w'][f][:,refids];rq=ref['body_quat_w'][f][:,refids]
  delta=rotation(q[:,7])*rotation(rq[:,7]).inv();xyzw=delta.as_quat();yaw=np.arctan2(2*(xyzw[:,3]*xyzw[:,2]+xyzw[:,0]*xyzw[:,1]),1-2*(xyzw[:,1]**2+xyzw[:,2]**2));dy=Rot.from_euler('z',yaw)
  anchor=p[:,7].copy();anchor[:,2]=rp[:,7,2];aligned=anchor[:,None]+np.einsum('tij,tkj->tki',dy.as_matrix(),rp-rp[:,7,None])
  record={'name':c['name'],'completed_window':c['completed_window'],'seconds':c['seconds'],'phases':{}}
  for phase,mask in [('whole',np.ones(len(f),bool)),('prefix',f<6000),('entry',(f>=6000)&(f<6173)),('support',(f>=6173)&(f<6460)),('recovery',(f>=6460)&(f<6750)),('tail',f>=6750)]:
   if not mask.any():continue
   ph={'observed_seconds':float(mask.sum()/50),'bodies':{}}
   for name,i in [('left_wrist',10),('right_wrist',13),('left_foot',3),('right_foot',6)]:
    world=np.linalg.norm(p[:,i]-rp[:,i],axis=-1);rel=np.linalg.norm(p[:,i]-aligned[:,i],axis=-1);dq=(dy*rotation(rq[:,i])).inv()*rotation(q[:,i]);ang=dq.magnitude();vel=np.linalg.norm(t['body_vel'][valid,j,i]-ref['body_lin_vel_w'][f,refids[i]],axis=-1)
    ph['bodies'][name]={'world_rmse_m':float(np.sqrt(np.mean(world[mask]**2))),'aligned_rmse_m':float(np.sqrt(np.mean(rel[mask]**2))),'aligned_p95_m':float(np.quantile(rel[mask],.95)),'orientation_rmse_deg':float(np.rad2deg(np.sqrt(np.mean(ang[mask]**2)))),'velocity_rmse_mps':float(np.sqrt(np.mean(vel[mask]**2)))}
   # Include the A3's actual large-foot lever arm: rigid collision-envelope toe/heel landmarks.
   ph['foot_landmarks']={}
   for side,i in [('left',3),('right',6)]:
    for feature,suffix,sign in [('toe','toe_clean_distal_native_capsule',1),('heel','rear_heel_native_capsule',-1)]:
     collision=next(c for c in LINKS[side+'_ankle_roll_Link'].findall('collision')if c.attrib['name']==side+'_'+suffix)
     offset=origin(collision.find('origin'))[:3,3].copy();offset[0]+=sign*float(collision.find('geometry/capsule').attrib['radius'])
     actual=p[:,i]+rotation(q[:,i]).apply(offset)
     goal=rp[:,i]+rotation(rq[:,i]).apply(offset)
     goal_aligned=aligned[:,i]+(dy*rotation(rq[:,i])).apply(offset)
     err=np.linalg.norm(actual-goal_aligned,axis=-1);world=np.linalg.norm(actual-goal,axis=-1)
     ph['foot_landmarks'][side+'_'+feature]={'aligned_rmse_m':float(np.sqrt(np.mean(err[mask]**2))),'world_rmse_m':float(np.sqrt(np.mean(world[mask]**2)))}
   ph['hands_aligned_rmse_m']=float(np.sqrt(np.mean([ph['bodies'][b]['aligned_rmse_m']**2 for b in ['left_wrist','right_wrist']])));ph['feet_aligned_rmse_m']=float(np.sqrt(np.mean([ph['bodies'][b]['aligned_rmse_m']**2 for b in ['left_foot','right_foot']])));record['phases'][phase]=ph
  out.append(record)
 (path/'precision_metrics.json').write_text(json.dumps(out,indent=2)+'\n');return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('evaluation',type=Path);a=p.parse_args();out=analyze(a.evaluation)
 for r in out:
  print(r['name'],r['completed_window'],r['seconds'])
  for phase,ph in r['phases'].items():print(' ',phase,round(ph['hands_aligned_rmse_m'],4),round(ph['feet_aligned_rmse_m'],4),{b:(round(v['aligned_rmse_m'],3),round(v['orientation_rmse_deg'],1))for b,v in ph['bodies'].items()})
