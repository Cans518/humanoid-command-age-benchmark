"""Communications-Aware Whole-Body (29-DOF Floating-Base) MuJoCo Digital Twin Benchmark.

Evaluates both A3 and Unitree G1 humanoid platforms executing the 148.18 s (7,409 ticks
at 50 Hz) Tai Chi whole-body motion under:
  Suite A: Sim-to-sim digital twin validation vs. archived Isaac Lab baselines
  Suite B: Sustained command delay sweep (0..80 ms), full-body vs. split upper-body
  Suite C: Industrial channel profiles (Spaced, Burst, TSN jitter, 5G URLLC mixed,
           Gilbert-Elliott Markov fading) x 16 paired seeds x 5 receiver/placement rules
  Suite D: Representative 50 Hz time-series traces for temporal mechanism figures

New per-rollout CSVs and time-series NPZ files are written to ./rerun/.
"""
import csv
import json
import os
import re
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
import torch

from network_channels import delivery_trace

ARCHIVE = Path(os.environ.get("TICPS_ARCHIVE", Path(__file__).resolve().parents[2] / "A3_G1_TaiJi_Final"))
OUT_DIR = Path(__file__).resolve().parent / "rerun"

A3_TRACKED = [
    "pelvis_link", "left_hip_roll_Link", "left_knee_Link", "left_ankle_roll_Link",
    "right_hip_roll_Link", "right_knee_Link", "right_ankle_roll_Link", "torso_Link",
    "left_shoulder_roll_Link", "left_elbow_Link", "left_wrist_yaw_Link",
    "right_shoulder_roll_Link", "right_elbow_Link", "right_wrist_yaw_Link",
]
G1_TRACKED = [
    "pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
    "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "torso_link",
    "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link",
    "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link",
]


def quat_inv(q):
    out = q.copy()
    out[..., 1:] *= -1.0
    return out


def quat_mul(q1, q2):
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], axis=-1)


def quat_rotate(q, v):
    w = q[..., 0:1]
    u = q[..., 1:4]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def quat_rotate_inverse(q, v):
    return quat_rotate(quat_inv(q), v)


def quat_to_mat_first2(q):
    w, x, y, z = q[0], q[1], q[2], q[3]
    return np.array([
        1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z),
        2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z),
        2.0 * (x * z - w * y), 2.0 * (y * z + w * x),
    ], dtype=np.float64)


def build_a3_model():
    a3_dir = ARCHIVE / "robots/a3"
    params = json.loads((a3_dir / "config/robot_parameters.json").read_text())
    manifest = json.loads((a3_dir / "target/motion.manifest.json").read_text())
    urdf = ET.parse(a3_dir / params["asset"])
    root = urdf.getroot()
    foot_links = {"left_ankle_roll_Link", "right_ankle_roll_Link"}
    for link in root.findall("link"):
        for v in list(link.findall("visual")):
            link.remove(v)
        for c in list(link.findall("collision")):
            if link.get("name") not in foot_links:
                link.remove(c)
    comp = ET.Element("mujoco")
    ET.SubElement(comp, "compiler", balanceinertia="true", discardvisual="true", fusestatic="false")
    root.insert(0, comp)
    imported = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    with tempfile.TemporaryDirectory() as tmp:
        xml = Path(tmp) / "a3.xml"
        mj.mj_saveLastXML(str(xml), imported)
        mxml = ET.parse(xml).getroot()
    opt = mxml.find("option")
    if opt is None:
        opt = ET.SubElement(mxml, "option")
    opt.set("timestep", "0.005")
    opt.set("integrator", "implicitfast")
    opt.set("iterations", "25")
    opt.set("ls_iterations", "15")

    worldbody = mxml.find("worldbody")
    floor = ET.Element("geom", name="floor", type="plane", size="0 0 0.05",
                       friction="1.0 0.005 0.0001", contype="1", conaffinity="2")
    worldbody.insert(0, floor)
    root_body = worldbody.find("body")
    assert root_body.get("name") == "pelvis_link"
    root_body.insert(0, ET.Element("freejoint", name="root_freejoint"))
    for g in worldbody.findall(".//geom"):
        if g.get("name") != "floor":
            g.set("friction", "1.0 0.005 0.0001")
            g.set("contype", "2")
            g.set("conaffinity", "1")

    actuators = ET.SubElement(mxml, "actuator")
    joint_names = manifest["joint_names"]
    scales = np.zeros(29, dtype=np.float64)
    defaults = np.zeros(29, dtype=np.float64)
    limits = np.zeros(29, dtype=np.float64)
    for i, name in enumerate(joint_names):
        matched = None
        for grp in params["actuators"].values():
            for pat in grp["joint_names_expr"]:
                if re.fullmatch(pat, name):
                    matched = (grp, pat)
                    break
            if matched:
                break
        grp, pat = matched
        kp = float(grp["stiffness"][pat])
        kd = float(grp["damping"][pat])
        lim = float(grp["effort_limit_sim"][pat])
        arm = float(grp["armature"][pat])
        fric = float(grp["friction"][pat])
        jel = mxml.find(f".//worldbody//joint[@name='{name}']")
        jel.set("armature", str(arm))
        jel.set("frictionloss", str(fric))
        ET.SubElement(actuators, "position", name=f"act_{name}", joint=name,
                      kp=str(kp), kv=str(kd), forcelimited="true",
                      forcerange=f"{-lim} {lim}")
        scales[i] = 0.25 * lim / kp
        defaults[i] = float(params["initial_joint_pos"][name])
        limits[i] = lim
    model = mj.MjModel.from_xml_string(ET.tostring(mxml, encoding="unicode"))
    return model, manifest, scales, defaults, limits


def build_g1_model():
    g1_dir = ARCHIVE / "robots/g1"
    urdf_path = ARCHIVE / "vendor/whole_body_tracking/source/whole_body_tracking/whole_body_tracking/assets/unitree_description/urdf/g1/main.urdf"
    manifest = json.loads((g1_dir / "target/motion.manifest.json").read_text())
    urdf = ET.parse(urdf_path)
    root = urdf.getroot()
    foot_links = {"left_ankle_roll_link", "right_ankle_roll_link"}
    c_idx = 0
    for link in root.findall("link"):
        for v in list(link.findall("visual")):
            link.remove(v)
        for c in list(link.findall("collision")):
            if link.get("name") not in foot_links:
                link.remove(c)
            else:
                if not c.get("name"):
                    c.set("name", f"foot_col_{c_idx}")
                    c_idx += 1
    comp = ET.Element("mujoco")
    ET.SubElement(comp, "compiler", balanceinertia="true", discardvisual="true", fusestatic="false")
    root.insert(0, comp)
    imported = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    with tempfile.TemporaryDirectory() as tmp:
        xml = Path(tmp) / "g1.xml"
        mj.mj_saveLastXML(str(xml), imported)
        mxml = ET.parse(xml).getroot()
    opt = mxml.find("option")
    if opt is None:
        opt = ET.SubElement(mxml, "option")
    opt.set("timestep", "0.005")
    opt.set("integrator", "implicitfast")
    opt.set("iterations", "25")
    opt.set("ls_iterations", "15")

    worldbody = mxml.find("worldbody")
    floor = ET.Element("geom", name="floor", type="plane", size="0 0 0.05",
                       friction="1.0 0.005 0.0001", contype="1", conaffinity="2")
    worldbody.insert(0, floor)
    root_body = worldbody.find("body")
    assert root_body.get("name") == "pelvis"
    root_body.insert(0, ET.Element("freejoint", name="root_freejoint"))
    for g in worldbody.findall(".//geom"):
        if g.get("name") != "floor":
            if g.get("type") == "cylinder":
                g.set("type", "capsule")
            g.set("friction", "1.0 0.005 0.0001")
            g.set("contype", "2")
            g.set("conaffinity", "1")

    ARM_5020, ARM_7520_14, ARM_7520_22, ARM_4010 = 0.003609725, 0.010177520, 0.025101925, 0.00425
    NF = 10.0 * 2.0 * 3.1415926535
    DR = 2.0
    def kp_kd(arm):
        return arm * NF * NF, 2.0 * DR * arm * NF

    spec = [
        (r".*_hip_pitch_joint", ARM_7520_14, 88.0, -0.312),
        (r".*_hip_yaw_joint", ARM_7520_14, 88.0, 0.0),
        (r".*_hip_roll_joint", ARM_7520_22, 139.0, 0.0),
        (r".*_knee_joint", ARM_7520_22, 139.0, 0.669),
        (r".*_ankle_pitch_joint", 2.0 * ARM_5020, 50.0, -0.363),
        (r".*_ankle_roll_joint", 2.0 * ARM_5020, 50.0, 0.0),
        (r"waist_roll_joint", 2.0 * ARM_5020, 50.0, 0.0),
        (r"waist_pitch_joint", 2.0 * ARM_5020, 50.0, 0.0),
        (r"waist_yaw_joint", ARM_7520_14, 88.0, 0.0),
        (r"left_shoulder_pitch_joint", ARM_5020, 25.0, 0.2),
        (r"right_shoulder_pitch_joint", ARM_5020, 25.0, 0.2),
        (r"left_shoulder_roll_joint", ARM_5020, 25.0, 0.2),
        (r"right_shoulder_roll_joint", ARM_5020, 25.0, -0.2),
        (r".*_shoulder_yaw_joint", ARM_5020, 25.0, 0.0),
        (r".*_elbow_joint", ARM_5020, 25.0, 0.6),
        (r".*_wrist_roll_joint", ARM_5020, 25.0, 0.0),
        (r".*_wrist_pitch_joint", ARM_4010, 5.0, 0.0),
        (r".*_wrist_yaw_joint", ARM_4010, 5.0, 0.0),
    ]
    actuators = ET.SubElement(mxml, "actuator")
    joint_names = manifest["joint_names"]
    scales = np.zeros(29, dtype=np.float64)
    defaults = np.zeros(29, dtype=np.float64)
    limits = np.zeros(29, dtype=np.float64)
    for i, name in enumerate(joint_names):
        _, arm, lim, q0 = [s for s in spec if re.fullmatch(s[0], name)][0]
        kp, kd = kp_kd(arm)
        jel = mxml.find(f".//worldbody//joint[@name='{name}']")
        jel.set("armature", str(arm))
        ET.SubElement(actuators, "position", name=f"act_{name}", joint=name,
                      kp=str(kp), kv=str(kd), forcelimited="true",
                      forcerange=f"{-lim} {lim}")
        scales[i] = 0.25 * lim / kp
        defaults[i] = q0
        limits[i] = lim
    model = mj.MjModel.from_xml_string(ET.tostring(mxml, encoding="unicode"))
    return model, manifest, scales, defaults, limits


def load_fast_policy(ckpt_path: Path):
    st = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    norm = st["obs_norm_state_dict"]
    p = st["model_state_dict"]
    mean = norm["_mean"].squeeze(0).numpy().astype(np.float32)
    inv_std = (1.0 / (norm["_std"].squeeze(0).numpy().astype(np.float32) + 0.01)).astype(np.float32)
    has_bal = "actor.0.balance_weight" in p
    w0T = np.ascontiguousarray(p["actor.0.weight"].numpy().astype(np.float32).T)
    b0 = p["actor.0.bias"].numpy().astype(np.float32)
    wbT = np.ascontiguousarray(p["actor.0.balance_weight"].numpy().astype(np.float32).T) if has_bal else None
    w2T = np.ascontiguousarray(p["actor.2.weight"].numpy().astype(np.float32).T)
    b2 = p["actor.2.bias"].numpy().astype(np.float32)
    w4T = np.ascontiguousarray(p["actor.4.weight"].numpy().astype(np.float32).T)
    b4 = p["actor.4.bias"].numpy().astype(np.float32)
    w6T = np.ascontiguousarray(p["actor.6.weight"].numpy().astype(np.float32).T)
    b6 = p["actor.6.bias"].numpy().astype(np.float32)

    def predict(obs64):
        x = (obs64.astype(np.float32) - mean) * inv_std
        h = (x[:160] @ w0T + b0 + x[160:] @ wbT) if has_bal else (x @ w0T + b0)
        h = np.where(h > 0.0, h, np.expm1(np.minimum(h, 0.0)))
        h = h @ w2T + b2
        h = np.where(h > 0.0, h, np.expm1(np.minimum(h, 0.0)))
        h = h @ w4T + b4
        h = np.where(h > 0.0, h, np.expm1(np.minimum(h, 0.0)))
        return (h @ w6T + b6).astype(np.float64)

    return predict, has_bal


# Per-worker cached context so each process loads model & motion once
_WORKER_CTX = {}


def _get_ctx(robot: str, ckpt_label: str):
    key = (robot, ckpt_label)
    if key in _WORKER_CTX:
        return _WORKER_CTX[key]
    if robot == "a3":
        model, manifest, scales, defaults, limits = build_a3_model()
        motion_path = ARCHIVE / "robots/a3/target/motion.npz"
        ckpt_path = ARCHIVE / ("robots/a3/models/final.pt" if ckpt_label == "export" else "robots/a3/training_inputs/resume.pt")
        anchor_name, pelvis_name = "torso_Link", "pelvis_link"
        foot_names = ["left_ankle_roll_Link", "right_ankle_roll_Link"]
        wrist_names = ["left_wrist_yaw_Link", "right_wrist_yaw_Link"]
        tracked_names = A3_TRACKED
    else:
        model, manifest, scales, defaults, limits = build_g1_model()
        motion_path = ARCHIVE / "robots/g1/target/motion.npz"
        ckpt_path = ARCHIVE / ("robots/g1/models/final.pt" if ckpt_label == "export" else "robots/g1/training_inputs/resume.pt")
        anchor_name, pelvis_name = "torso_link", "pelvis"
        foot_names = ["left_ankle_roll_link", "right_ankle_roll_link"]
        wrist_names = ["left_wrist_yaw_link", "right_wrist_yaw_link"]
        tracked_names = G1_TRACKED

    with np.load(motion_path) as mnpz:
        motion = {k: mnpz[k].copy() for k in ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w", "planned_contact")}
    # Also compute support transition mask and A3-G1 disagreement mask
    with np.load(ARCHIVE / "robots/a3/target/motion.npz") as ma3, np.load(ARCHIVE / "robots/g1/target/motion.npz") as mg1:
        ca3, cg1 = ma3["planned_contact"], mg1["planned_contact"]
        disagree_mask = np.any(ca3[1:] != cg1[1:], axis=1)
    pc = motion["planned_contact"]  # (7410, 2)
    single_mask = (pc[1:, 0] ^ pc[1:, 1])
    # Transition frames in this robot's planned contact
    trans_idx = np.where(np.any(pc[1:] != pc[:-1], axis=1))[0]
    near_trans = np.zeros(7409, dtype=bool)
    for ti in trans_idx:
        lo, hi = max(0, ti - 20), min(7409, ti + 21)  # +/- 0.40 s
        near_trans[lo:hi] = True

    predict, has_bal = load_fast_policy(ckpt_path)
    joint_names = manifest["joint_names"]
    body_names = manifest["body_names"]
    arm_mask = np.array([bool(re.search(r"shoulder|elbow|wrist", n)) for n in joint_names], dtype=bool)
    assert arm_mask.sum() == 14

    j_qpos = np.array([model.jnt_qposadr[model.joint(n).id] for n in joint_names])
    j_qvel = np.array([model.jnt_dofadr[model.joint(n).id] for n in joint_names])
    anchor_mid = model.body(anchor_name).id
    pelvis_mid = model.body(pelvis_name).id
    anchor_rid = body_names.index(anchor_name)
    pelvis_rid = body_names.index(pelvis_name)
    tracked_mids = np.array([model.body(n).id for n in tracked_names])
    tracked_rids = np.array([body_names.index(n) for n in tracked_names])
    wrist_mids = np.array([model.body(n).id for n in wrist_names])
    wrist_rids = np.array([body_names.index(n) for n in wrist_names])
    all_mids = np.array([model.body(n).id for n in body_names])
    body_masses = np.array([model.body_mass[bid] for bid in all_mids])
    mass_weights = body_masses / body_masses.sum()
    foot_all_idx = [body_names.index(f) for f in foot_names]

    ctx = dict(
        robot=robot, ckpt_label=ckpt_label, model=model, manifest=manifest,
        scales=scales, defaults=defaults, limits=limits, motion=motion,
        predict=predict, has_bal=has_bal, arm_mask=arm_mask,
        j_qpos=j_qpos, j_qvel=j_qvel, anchor_mid=anchor_mid, pelvis_mid=pelvis_mid,
        anchor_rid=anchor_rid, pelvis_rid=pelvis_rid,
        tracked_mids=tracked_mids, tracked_rids=tracked_rids,
        wrist_mids=wrist_mids, wrist_rids=wrist_rids,
        all_mids=all_mids, mass_weights=mass_weights, foot_all_idx=foot_all_idx,
        single_mask=single_mask, near_trans=near_trans, disagree_mask=disagree_mask,
    )
    _WORKER_CTX[key] = ctx
    return ctx


def execute_rollout(ctx, profile: str, seed: int, receiver: str, dv_x: float = 0.0,
                    fresh_traj=None, record_trace: bool = False):
    model = ctx["model"]
    motion = ctx["motion"]
    m_q, m_dq = motion["joint_pos"], motion["joint_vel"]
    m_bpos, m_bquat = motion["body_pos_w"], motion["body_quat_w"]
    m_blvel, m_bavel = motion["body_lin_vel_w"], motion["body_ang_vel_w"]
    scales, defaults, limits = ctx["scales"], ctx["defaults"], ctx["limits"]
    j_qpos, j_qvel = ctx["j_qpos"], ctx["j_qvel"]
    anchor_mid, pelvis_mid = ctx["anchor_mid"], ctx["pelvis_mid"]
    anchor_rid, pelvis_rid = ctx["anchor_rid"], ctx["pelvis_rid"]
    tracked_mids, tracked_rids = ctx["tracked_mids"], ctx["tracked_rids"]
    wrist_mids, wrist_rids = ctx["wrist_mids"], ctx["wrist_rids"]
    all_mids, mass_weights, foot_all_idx = ctx["all_mids"], ctx["mass_weights"], ctx["foot_all_idx"]
    predict, has_bal, arm_mask = ctx["predict"], ctx["has_bal"], ctx["arm_mask"]

    frames = 7409
    latest, drops, _, _ = delivery_trace(frames, profile, seed)
    age_ticks = np.arange(frames, dtype=np.int64) - latest

    # Receiver rule
    if receiver == "hold":
        use_local = np.zeros(frames, dtype=bool)
        split_upper = False
    elif receiver.startswith("rta_tau"):
        tau_max = int(receiver[7:])
        use_local = age_ticks > tau_max
        split_upper = False
    elif receiver == "split_upper":
        # Lower-body + waist (15 DOF) always deterministic onboard; 14 arm joints use delayed link
        use_local = np.zeros(frames, dtype=bool)
        split_upper = True
    else:
        raise ValueError(f"Unknown receiver: {receiver}")

    d = mj.MjData(model)
    d.qpos[0:3] = m_bpos[0, pelvis_rid]
    d.qpos[3:7] = m_bquat[0, pelvis_rid]
    d.qpos[j_qpos] = m_q[0]
    v0 = m_blvel[0, pelvis_rid].copy()
    v0[0] += dv_x
    d.qvel[0:3] = v0
    d.qvel[3:6] = quat_rotate_inverse(d.qpos[3:7], m_bavel[0, pelvis_rid])
    d.qvel[j_qvel] = m_dq[0]
    mj.mj_forward(model, d)
    # Verify vectorized origin velocity == mj_objectVelocity on step 0 when has_bal
    pelvis_subroot = int(model.body_rootid[pelvis_mid])
    all_subroots = model.body_rootid[all_mids]
    if has_bal and seed == 0 and profile == "delay0" and dv_x == 0.0:
        mj.mj_comVel(model, d)
        vel6 = np.zeros(6)
        bvel_ref = np.empty((len(all_mids), 3))
        for k, bid in enumerate(all_mids):
            mj.mj_objectVelocity(model, d, mj.mjtObj.mjOBJ_XBODY, bid, vel6, 0)
            bvel_ref[k] = vel6[3:6]
        cvel = d.cvel[all_mids]
        bvel_vec = cvel[:, 3:6] + np.cross(cvel[:, :3], d.xpos[all_mids] - d.subtree_com[all_subroots])
        assert np.max(np.abs(bvel_ref - bvel_vec)) < 1e-10, f"Vectorized origin vel mismatch: {np.max(np.abs(bvel_ref - bvel_vec))}"

    grav = np.array([0.0, 0.0, -1.0])
    last_act = np.zeros(29, dtype=np.float64)
    issued = np.empty((frames, 29), dtype=np.float64)
    prev_tau = np.zeros(29, dtype=np.float64)

    # Preallocate per-tick recording arrays
    tracked_hist = np.empty((frames, len(tracked_mids), 3), dtype=np.float32) if (fresh_traj is None or record_trace) else None
    wrist_hist = np.empty((frames, 2, 3), dtype=np.float32) if (fresh_traj is None or record_trace) else None

    world_sq = pelvis_sq = joint_sq = wrist_ref_sq = 0.0
    wb_fresh_sq = wrist_fresh_sq = 0.0
    wrist_fresh_list = np.empty(frames, dtype=np.float64)
    tilt_sq = 0.0
    max_tilt_deg = 0.0
    max_az_err = 0.0
    tau_sq = 0.0
    tau_rate_sq = 0.0
    sat_count = 0
    pos_power_sum = 0.0
    net_power_sum = 0.0

    if record_trace:
        tr_az = np.full(frames, np.nan, dtype=np.float32)
        tr_az_err = np.full(frames, np.nan, dtype=np.float32)
        tr_tilt = np.full(frames, np.nan, dtype=np.float32)
        tr_wdev = np.full(frames, np.nan, dtype=np.float32)
        tr_wbdev = np.full(frames, np.nan, dtype=np.float32)
        tr_tau = np.full(frames, np.nan, dtype=np.float32)
        tr_ppow = np.full(frames, np.nan, dtype=np.float32)

    survived = frames
    term_reason = "completed"
    obs_dim = 164 if has_bal else 160
    obs = np.empty(obs_dim, dtype=np.float64)

    for t in range(frames):
        # Build observation
        obs[0:29] = m_q[t]
        obs[29:58] = m_dq[t]
        rob_apos = d.xpos[anchor_mid]
        rob_aquat = d.xquat[anchor_mid]
        obs[58:61] = quat_rotate_inverse(rob_aquat, m_bpos[t, anchor_rid] - rob_apos)
        obs[61:67] = quat_to_mat_first2(quat_mul(quat_inv(rob_aquat), m_bquat[t, anchor_rid]))

        # Pelvis velocity in pelvis frame (exact vectorized cvel -> body origin)
        cvel_p = d.cvel[pelvis_mid]
        p_lin_w = cvel_p[3:6] + np.cross(cvel_p[:3], d.xpos[pelvis_mid] - d.subtree_com[pelvis_subroot])
        root_q = d.xquat[pelvis_mid]
        obs[67:70] = quat_rotate_inverse(root_q, p_lin_w)
        obs[70:73] = quat_rotate_inverse(root_q, cvel_p[:3])
        obs[73:102] = d.qpos[j_qpos] - defaults
        obs[102:131] = d.qvel[j_qvel]
        obs[131:160] = last_act

        if has_bal:
            bpos = d.xpos[all_mids]
            cvel_all = d.cvel[all_mids]
            bvel = cvel_all[:, 3:6] + np.cross(cvel_all[:, :3], bpos - d.subtree_com[all_subroots])
            proxy = (bpos * mass_weights[:, None]).sum(0)
            proxy_vel = (bvel * mass_weights[:, None]).sum(0)
            fpos = bpos[foot_all_idx]
            fvel = bvel[foot_all_idx]
            lower = fpos[:, 2].min()
            sup = (fpos[:, 2] <= lower + 0.02).astype(np.float64)
            sup /= sup.sum()
            center = (fpos * sup[:, None]).sum(0)
            center_vel = (fvel * sup[:, None]).sum(0)
            r = quat_rotate_inverse(root_q, proxy - center)
            v = quat_rotate_inverse(root_q, proxy_vel - center_vel)
            obs[160:162] = np.clip(r[:2] / 0.2, -10.0, 10.0)
            obs[162:164] = np.clip(v[:2] / 0.5, -10.0, 10.0)

        act_fresh = predict(obs)
        issued[t] = act_fresh

        if split_upper:
            act = act_fresh.copy()
            act[arm_mask] = issued[latest[t], arm_mask]
        elif use_local[t]:
            act = act_fresh
        else:
            act = issued[latest[t]]

        last_act = act
        d.ctrl[:] = defaults + scales * act
        mj.mj_step(model, d, nstep=4)
        mj.mj_kinematics(model, d)
        mj.mj_comVel(model, d)

        # Actuator torque & mechanical power (at end of control tick)
        tau = d.actuator_force.copy()
        dq_now = d.qvel[j_qvel]
        tau_norm2 = float(np.sum(tau * tau))
        tau_sq += tau_norm2 / 29.0
        if t > 0:
            dtau = tau - prev_tau
            tau_rate_sq += float(np.sum(dtau * dtau)) / 29.0
        prev_tau = tau
        sat_count += int(np.sum(np.abs(tau) >= 0.98 * limits))
        p_j = tau * dq_now
        ppow = float(np.sum(np.maximum(0.0, p_j)))
        npow = float(np.sum(p_j))
        pos_power_sum += ppow
        net_power_sum += npow

        # Torso height & tilt
        ref_az = m_bpos[t, anchor_rid, 2]
        rob_az = d.xpos[anchor_mid, 2]
        az_err = abs(ref_az - rob_az)
        if az_err > max_az_err:
            max_az_err = az_err
        ref_g = quat_rotate_inverse(m_bquat[t, anchor_rid], grav)
        rob_g = quat_rotate_inverse(d.xquat[anchor_mid], grav)
        # Tilt error angle between reference and actual gravity projection
        dot_g = float(np.clip(np.dot(ref_g, rob_g), -1.0, 1.0))
        tilt_deg = float(np.degrees(np.arccos(dot_g)))
        tilt_sq += tilt_deg * tilt_deg
        if tilt_deg > max_tilt_deg:
            max_tilt_deg = tilt_deg

        # Tracking errors against t+1
        cur_tracked = d.xpos[tracked_mids]
        cur_wrists = d.xpos[wrist_mids]
        delta = cur_tracked - m_bpos[t + 1, tracked_rids]
        world_sq += float(np.mean(np.sum(delta * delta, axis=-1)))
        drel = delta - delta[0:1]
        pelvis_sq += float(np.mean(np.sum(drel * drel, axis=-1)))
        joint_sq += float(np.mean((d.qpos[j_qpos] - m_q[t + 1]) ** 2))
        # Torso-frame wrist error against reference
        w_ref_delta = cur_wrists - m_bpos[t + 1, wrist_rids]
        wrist_ref_sq += float(np.mean(np.sum(w_ref_delta * w_ref_delta, axis=-1)))

        if tracked_hist is not None:
            tracked_hist[t] = cur_tracked
            wrist_hist[t] = cur_wrists

        if fresh_traj is not None:
            ft_t, fw_t = fresh_traj[0][t], fresh_traj[1][t]
            wb_d = cur_tracked - ft_t
            wb_ms = float(np.mean(np.sum(wb_d * wb_d, axis=-1)))
            wb_fresh_sq += wb_ms
            w_d = cur_wrists - fw_t
            w_ms = float(np.mean(np.sum(w_d * w_d, axis=-1)))
            wrist_fresh_sq += w_ms
            wrist_fresh_list[t] = 1000.0 * np.sqrt(w_ms)
        else:
            wb_ms = 0.0
            w_ms = 0.0
            wrist_fresh_list[t] = 0.0

        if record_trace:
            tr_az[t] = rob_az
            tr_az_err[t] = az_err * 1000.0
            tr_tilt[t] = tilt_deg
            tr_wdev[t] = 1000.0 * np.sqrt(w_ms)
            tr_wbdev[t] = 1000.0 * np.sqrt(wb_ms)
            tr_tau[t] = np.sqrt(tau_norm2 / 29.0)
            tr_ppow[t] = ppow

        # MuJoCo completion uses only the two torso thresholds.
        if az_err > 0.25:
            survived = t + 1
            term_reason = "anchor_z"
            break
        if abs(ref_g[2] - rob_g[2]) > 0.8:
            survived = t + 1
            term_reason = "anchor_ori"
            break

    # Compute support-phase failure classification
    if term_reason != "completed":
        fi = survived - 1
        if ctx["near_trans"][fi]:
            fail_phase = "transition_0.4s"
        elif ctx["single_mask"][fi]:
            fail_phase = "single_support"
        else:
            fail_phase = "double_support"
        fail_disagree = int(ctx["disagree_mask"][fi])
    else:
        fail_phase = "none"
        fail_disagree = 0

    # Max consecutive local calls & stale ticks (over full or survived window)
    act_age = age_ticks[:survived]
    act_loc = use_local[:survived]
    def max_run(mask):
        if not np.any(mask):
            return 0
        padded = np.concatenate(([False], mask, [False]))
        idx = np.flatnonzero(padded[1:] != padded[:-1])
        return int(np.max(idx[1::2] - idx[0::2]))

    # Effective local fraction: for split_upper, 15/29 joints run locally every tick
    # We report both full-policy fallback pct and split-placement note
    local_pct = 100.0 * float(np.mean(act_loc))

    row = dict(
        robot=ctx["robot"],
        actor=ctx["ckpt_label"],
        profile=profile,
        seed=seed,
        receiver=receiver,
        dv_x=dv_x,
        drops=drops,
        drop_pct=100.0 * drops / frames,
        mean_age_ms=20.0 * float(np.mean(act_age)),
        p95_age_ms=20.0 * float(np.quantile(act_age, 0.95)),
        max_age_ms=20.0 * float(np.max(act_age)),
        max_consec_stale=max_run(act_age > 0),
        local_pct=local_pct,
        local_calls=int(np.sum(act_loc)),
        max_consec_local=max_run(act_loc),
        survived_ticks=survived,
        survived_s=0.02 * survived,
        completed=int(term_reason == "completed"),
        term_reason=term_reason,
        fail_phase=fail_phase,
        fail_in_disagree=fail_disagree,
        wb_dev_fresh_mm=1000.0 * float(np.sqrt(wb_fresh_sq / survived)),
        wrist_dev_fresh_mm=1000.0 * float(np.sqrt(wrist_fresh_sq / survived)),
        wrist_p95_fresh_mm=float(np.quantile(wrist_fresh_list[:survived], 0.95)),
        world_rmse_mm=1000.0 * float(np.sqrt(world_sq / survived)),
        pelvis_rel_rmse_mm=1000.0 * float(np.sqrt(pelvis_sq / survived)),
        joint_rmse_rad=float(np.sqrt(joint_sq / survived)),
        wrist_ref_rmse_mm=1000.0 * float(np.sqrt(wrist_ref_sq / survived)),
        max_torso_tilt_deg=max_tilt_deg,
        rms_torso_tilt_deg=float(np.sqrt(tilt_sq / survived)),
        max_anchor_z_err_mm=1000.0 * max_az_err,
        torque_rms_nm=float(np.sqrt(tau_sq / survived)),
        torque_rate_rms_nm=float(np.sqrt(tau_rate_sq / max(survived - 1, 1))),
        sat_rate_pct=100.0 * sat_count / (survived * 29.0),
        mean_pos_power_w=pos_power_sum / survived,
        mean_net_power_w=net_power_sum / survived,
    )

    trace = None
    if record_trace:
        trace = dict(
            age_ms=(20 * age_ticks).astype(np.int16),
            local_flag=use_local.astype(np.uint8),
            anchor_z=tr_az,
            anchor_z_err_mm=tr_az_err,
            torso_tilt_deg=tr_tilt,
            wrist_dev_mm=tr_wdev,
            wb_dev_mm=tr_wbdev,
            torque_rms_nm=tr_tau,
            pos_power_w=tr_ppow,
            survived_ticks=np.int32(survived),
        )
    return row, (tracked_hist, wrist_hist), trace


# Shared baselines for workers
_FRESH_BASELINES = {}


def _init_worker(baselines):
    global _FRESH_BASELINES
    _FRESH_BASELINES = baselines
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)


def _run_job(job):
    suite, robot, ckpt_label, profile, seed, receiver, dv_x = job
    ctx = _get_ctx(robot, ckpt_label)
    fresh = _FRESH_BASELINES.get((robot, ckpt_label))
    row, _, _ = execute_rollout(ctx, profile, seed, receiver, dv_x=dv_x, fresh_traj=fresh, record_trace=False)
    row["suite"] = suite
    return row


def write_csv(path: Path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    # Step 1: Compute exact 0 ms fresh baselines for (a3/g1) x (export/initial)
    print("=== Step 1: Computing 0 ms fresh whole-body baselines ===", flush=True)
    baselines = {}
    val_rows = []
    for robot in ("a3", "g1"):
        for ckpt in ("export", "initial"):
            ctx = _get_ctx(robot, ckpt)
            row, (th, wh), _ = execute_rollout(ctx, "delay0", 0, "hold", dv_x=0.0, fresh_traj=None)
            assert row["completed"] == 1, f"Fresh baseline failed for {robot} {ckpt}!"
            baselines[(robot, ckpt)] = (th, wh)
            row["suite"] = "validation"
            val_rows.append(row)
            print(f"  [{robot} {ckpt:7s}] COMPLETED 148.18s | World={row['world_rmse_mm']:.1f}mm PelvisRel={row['pelvis_rel_rmse_mm']:.1f}mm Joint={row['joint_rmse_rad']:.3f}rad Power={row['mean_pos_power_w']:.1f}W", flush=True)

    # Step 2: Build parallel job queue for Suites A (dv_x != 0), B (delay sweep), C (network & RTA)
    jobs = []
    # Suite A: remaining initial velocity offsets
    for robot in ("a3", "g1"):
        for ckpt in ("export", "initial"):
            for dv_x in (0.03, -0.03):
                jobs.append(("validation", robot, ckpt, "delay0", 0, "hold", dv_x))

    # Suite B: Fixed delay sweep (0, 20, 40, 60, 80 ms) for full-body hold vs split_upper
    for robot in ("a3", "g1"):
        for ckpt in ("export", "initial"):
            for d in (0, 1, 2, 3, 4):
                for rec in ("hold", "split_upper"):
                    jobs.append(("delay_sweep", robot, ckpt, f"delay{d}", 0, rec, 0.0))

    # Suite C: Industrial channels x 16 paired seeds x 5 receiver/placement policies (exported final actors)
    profiles = ["spaced_5pct", "burst_5pct", "tsn_jitter", "urllc_mixed", "ge_wireless"]
    receivers = ["hold", "rta_tau0", "rta_tau1", "rta_tau2", "split_upper"]
    n_seeds = 16
    for robot in ("a3", "g1"):
        for prof in profiles:
            for seed in range(n_seeds):
                for rec in receivers:
                    jobs.append(("network_rta", robot, "export", prof, seed, rec, 0.0))

    print(f"=== Step 2: Launching {len(jobs)} full 29-DOF rollouts across {min(16, os.cpu_count() or 4)} workers ===", flush=True)
    t_pool = time.perf_counter()
    results = []
    workers = min(16, os.cpu_count() or 4)
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(baselines,)) as ex:
        for idx, res in enumerate(ex.map(_run_job, jobs, chunksize=4), 1):
            results.append(res)
            if idx % 100 == 0 or idx == len(jobs):
                print(f"  Progress: {idx}/{len(jobs)} rollouts completed ({time.perf_counter()-t_pool:.1f}s)", flush=True)

    # Save Suite A, B, C CSVs
    suite_a = val_rows + [r for r in results if r["suite"] == "validation"]
    suite_b = [r for r in results if r["suite"] == "delay_sweep"]
    suite_c = [r for r in results if r["suite"] == "network_rta"]
    write_csv(OUT_DIR / "validation_results.csv", suite_a)
    write_csv(OUT_DIR / "delay_sweep_results.csv", suite_b)
    write_csv(OUT_DIR / "network_rta_results.csv", suite_c)

    # Step 3: Record full 50 Hz representative time-series traces (Suite D)
    print("=== Step 3: Recording 50 Hz representative time-series traces ===", flush=True)
    trace_specs = [
        ("a3", "delay0", 0, "hold"),
        ("a3", "delay1", 0, "hold"),
        ("a3", "delay2", 0, "split_upper"),
        ("a3", "burst_5pct", 0, "hold"),
        ("a3", "burst_5pct", 0, "rta_tau1"),
        ("a3", "burst_5pct", 0, "split_upper"),
        ("a3", "ge_wireless", 0, "hold"),
        ("a3", "ge_wireless", 0, "rta_tau0"),
        ("a3", "ge_wireless", 0, "rta_tau1"),
        ("a3", "ge_wireless", 0, "split_upper"),
        ("g1", "delay0", 0, "hold"),
        ("g1", "delay1", 0, "hold"),
        ("g1", "delay2", 0, "split_upper"),
        ("g1", "burst_5pct", 0, "hold"),
        ("g1", "burst_5pct", 0, "rta_tau1"),
        ("g1", "burst_5pct", 0, "split_upper"),
        ("g1", "ge_wireless", 0, "hold"),
        ("g1", "ge_wireless", 0, "rta_tau0"),
        ("g1", "ge_wireless", 0, "rta_tau1"),
        ("g1", "ge_wireless", 0, "split_upper"),
    ]
    trace_bundle = {}
    for robot, prof, seed, rec in trace_specs:
        ctx = _get_ctx(robot, "export")
        _, _, tr = execute_rollout(ctx, prof, seed, rec, dv_x=0.0,
                                   fresh_traj=baselines[(robot, "export")], record_trace=True)
        prefix = f"{robot}__{prof}__s{seed}__{rec}"
        for k, v in tr.items():
            trace_bundle[f"{prefix}__{k}"] = v
    # Also store planned support flags for both robots
    with np.load(ARCHIVE / "robots/a3/target/motion.npz") as ma3, np.load(ARCHIVE / "robots/g1/target/motion.npz") as mg1:
        trace_bundle["a3_planned_contact"] = ma3["planned_contact"].astype(np.uint8)
        trace_bundle["g1_planned_contact"] = mg1["planned_contact"].astype(np.uint8)
    np.savez_compressed(OUT_DIR / "timeseries_traces.npz", **trace_bundle)

    print(f"=== ALL DONE in {time.perf_counter()-t_all:.1f}s! ===", flush=True)
    print(f"Saved: validation ({len(suite_a)}), delay_sweep ({len(suite_b)}), network_rta ({len(suite_c)}), traces ({len(trace_specs)})", flush=True)


if __name__ == "__main__":
    main()
