"""Report valid native execution only; do not score held/inactive trajectory frames."""
import argparse,json,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
D=Path(__file__).resolve().parent;sys.path.insert(0,str(D))
from kinematics import LINKS,origin
p=argparse.ArgumentParser();p.add_argument('evaluation',type=Path);a=p.parse_args()
t=np.load(a.evaluation/'trajectory.npz');result=json.loads((a.evaluation/'result.json').read_text());ref=np.load(result['reference']);mf=json.loads(Path(result['reference']).with_suffix('.manifest.json').read_text());selected=['pelvis_link','left_hip_roll_Link','left_knee_Link','left_ankle_roll_Link','right_hip_roll_Link','right_knee_Link','right_ankle_roll_Link','torso_Link','left_shoulder_roll_Link','left_elbow_Link','left_wrist_yaw_Link','right_shoulder_roll_Link','right_elbow_Link','right_wrist_yaw_Link']
footids=[selected.index(s+'_ankle_roll_Link')for s in ['left','right']];refids=[mf['body_names'].index(s+'_ankle_roll_Link')for s in ['left','right']]
def sole(pos,quat,side):
    rots=Rotation.from_quat(quat[:,[1,2,3,0]]).as_matrix();heights=[]
    for coll in LINKS[side+'_ankle_roll_Link'].findall('collision'):
        tr=origin(coll.find('origin'));cp=pos+rots@tr[:3,3];cr=rots@tr[:3,:3];g=coll.find('geometry');cap=g.find('capsule');box=g.find('box')
        if cap is not None:z=cp[:,2]-np.abs(cr[:,2,2])*float(cap.attrib['length'])/2-float(cap.attrib['radius'])
        elif box is not None:z=cp[:,2]-np.abs(cr[:,2,:3])@np.fromstring(box.attrib['size'],sep=' ')/2
        else:raise RuntimeError('Unknown geometry')
        heights.append(z)
    return np.min(heights,axis=0)
out=[]
for j,case in enumerate(result['cases']):
    valid=np.flatnonzero(t['live'][:,j]);f=t['frame'][valid,j].astype(int);pos=t['body_pos'][valid,j];q=t['body_quat'][valid,j];force=t['foot_contact_force'][valid,j,:,2];target=ref['body_pos_w'][f][:,refids]
    z=np.column_stack([sole(pos[:,i],q[:,i],s)for i,s in zip(footids,['left','right'])]);core=(f>=6173)&(f<6460);r={'name':case['name'],'completed_window':case['completed_window'],'seconds':case['seconds'],'last_source_second':float(f[-1])/50,'core_observed_seconds':float(core.sum())*.02,'feet_position_rmse_m':float(np.sqrt(((pos[:,footids]-target)**2).sum(-1).mean()))}
    if core.any():
        afoot=pos[core,footids[1],:2];step=np.linalg.norm(np.diff(afoot,axis=0),axis=1);r.update({'core_right_foot_contact_fraction_Fz_gt100N':float(np.mean(force[core,1]>100)),'core_left_foot_unloaded_fraction_Fz_lt30N':float(np.mean(force[core,0]<30)),'core_left_sole_max_m':float(z[core,0].max()),'core_right_sole_abs_p95_m':float(np.quantile(abs(z[core,1]),.95)),'core_right_foot_total_xy_path_m':float(step.sum()),'core_right_foot_displacement_m':float(np.linalg.norm(afoot[-1]-afoot[0]))})
    target_sole=np.load(Path(result['reference']).with_suffix('.sole.npy'))[f]
    high=core & (target_sole[:,0]>.05)
    if high.any():
        r.update({'reference_high_lift_observed_seconds':float(high.sum())*.02,'actual_left_sole_above5cm_fraction_during_reference_high_lift':float(np.mean(z[high,0]>.05)),'left_grounded_and_loaded_fraction_during_reference_high_lift':float(np.mean((z[high,0]<.02)&(force[high,0]>30)))})
    out.append(r)
(a.evaluation/'support_metrics.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
