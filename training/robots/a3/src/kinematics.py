"""Independent URDF FK and original collision-sole geometry; no simulation."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
D=Path(__file__).resolve().parent
URDF=D.parent/'assets/urdf/a3_089_rigid_foot.urdf'
U=ET.parse(URDF).getroot();LINKS={x.attrib['name']:x for x in U.findall('link')};JOINTS=U.findall('joint')
def origin(node):
 t=np.eye(4)
 if node is not None:t[:3,3]=np.fromstring(node.attrib.get('xyz','0 0 0'),sep=' ');t[:3,:3]=Rotation.from_euler('xyz',np.fromstring(node.attrib.get('rpy','0 0 0'),sep=' ')).as_matrix()
 return t
def fk(q,root_pos,root_quat_wxyz,names):
 n=len(q);T={'pelvis_link':np.tile(np.eye(4),(n,1,1))};T['pelvis_link'][:,:3,3]=root_pos;T['pelvis_link'][:,:3,:3]=Rotation.from_quat(root_quat_wxyz[:,[1,2,3,0]]).as_matrix();ids={name:i for i,name in enumerate(names)};pending=JOINTS.copy()
 while pending:
  progressed=False
  for j in pending.copy():
   parent=j.find('parent').attrib['link'];child=j.find('child').attrib['link']
   if parent not in T:continue
   tr=np.tile(origin(j.find('origin')),(n,1,1))
   if j.attrib['type']!='fixed':
    angle=q[:,ids[j.attrib['name']]];axis=np.fromstring(j.find('axis').attrib['xyz'],sep=' ');r=np.tile(np.eye(4),(n,1,1));r[:,:3,:3]=Rotation.from_rotvec(angle[:,None]*axis).as_matrix();tr=tr@r
   T[child]=T[parent]@tr;pending.remove(j);progressed=True
  if not progressed:raise RuntimeError('Unresolved URDF joint tree')
 return T
def soles(T):
 out=[]
 for side in ['left','right']:
  name=side+'_ankle_roll_Link';heights=[]
  for c in LINKS[name].findall('collision'):
   t=T[name]@origin(c.find('origin'));g=c.find('geometry');cap=g.find('capsule');box=g.find('box')
   if cap is not None:z=t[:,2,3]-np.abs(t[:,2,2])*float(cap.attrib['length'])/2-float(cap.attrib['radius'])
   elif box is not None:z=t[:,2,3]-np.abs(t[:,2,:3])@np.fromstring(box.attrib['size'],sep=' ')/2
   else:raise RuntimeError('Unhandled sole geometry')
   heights.append(z)
  out.append(np.min(heights,axis=0))
 return np.array(out).T
def com(T):
 total=0.;weighted=np.zeros((len(T['pelvis_link']),3))
 for name,l in LINKS.items():
  i=l.find('inertial')
  if i is None:continue
  mass=float(i.find('mass').attrib['value'])
  if mass<=0:continue
  offset=origin(i.find('origin'))[:3,3];weighted+=mass*(T[name][:,:3,3]+T[name][:,:3,:3]@offset);total+=mass
 return weighted/total
