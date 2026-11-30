"""Reproduce the fixed-torso A3 arm experiments from the delivered robot archive.

Run: python arm_benchmark.py PATH_TO_A3_G1_TaiJi_Final OUTPUT_DIRECTORY
Dependencies used: MuJoCo 3.1.6, torch 2.1.2 (CPU), NumPy 1.24.4.
"""
import argparse
import csv
import json
import re
import tempfile
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
import torch
from torch.nn import functional as F

from command_channel import delivery_trace


def arm_plant(a3, params):
    urdf = ET.parse(a3 / params["asset"])
    root = ET.Element("robot", name="a3_left_arm")
    joints = [j for j in urdf.findall("joint") if re.fullmatch(
        r"left_(shoulder_.*|elbow|wrist_.*|hand)_joint", j.get("name"))]
    names = [j.get("name") for j in joints if j.get("type") != "fixed"]
    links = {"torso_Link"} | {j.find("child").get("link") for j in joints}
    for link in urdf.findall("link"):
        if link.get("name") in links:
            for element in link.findall("visual") + link.findall("collision"):
                link.remove(element)
            root.append(link)
    root.extend(joints)
    imported = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    with tempfile.TemporaryDirectory() as tmp:
        xml = Path(tmp) / "arm.xml"
        mj.mj_saveLastXML(str(xml), imported)
        model_xml = ET.parse(xml).getroot()
    ET.SubElement(model_xml, "option", timestep="0.005", integrator="implicitfast")
    actuators = ET.SubElement(model_xml, "actuator")
    arm = params["actuators"]["arms"]
    scales, offsets = [], []
    for name in names:
        pattern, = [p for p in arm["joint_names_expr"] if re.fullmatch(p, name)]
        kp, kd, limit = [arm[k][pattern] for k in ("stiffness", "damping", "effort_limit_sim")]
        element = model_xml.find(".//worldbody//joint[@name='%s']" % name)
        element.set("armature", str(arm["armature"][pattern]))
        element.set("frictionloss", str(arm["friction"][pattern]))
        ET.SubElement(actuators, "position", joint=name, kp=str(kp), kv=str(kd),
                      forcelimited="true", forcerange=f"{-limit} {limit}")
        scales.append(0.25 * limit / kp)
        offsets.append(params["initial_joint_pos"][name])
    model = mj.MjModel.from_xml_string(ET.tostring(model_xml, encoding="unicode"))
    assert model.nq == model.nu == 7
    assert [model.joint(i).name for i in range(7)] == names
    return model, names, np.array(scales), np.array(offsets)


def policy(checkpoint):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    norm, params = state["obs_norm_state_dict"], state["model_state_dict"]
    def predict(obs):
        x = (torch.from_numpy(obs) - norm["_mean"]) / (norm["_std"] + 0.01)
        for layer in (0, 2, 4):
            x = F.elu(F.linear(x, params[f"actor.{layer}.weight"], params[f"actor.{layer}.bias"]))
        return F.linear(x, params["actor.6.weight"], params["actor.6.bias"]).numpy()
    return predict


def scenarios(frames, seeds):
    runs = [(f"delay{delay}", 0, False) for delay in (0, 1, 2, 4)]
    for seed in range(seeds):
        for profile in ("isolated", "burst", "mixed"):
            runs.append((profile, seed, False))
            runs.append((profile, seed, True))
    traces = [delivery_trace(frames, profile, seed) for profile, seed, _ in runs]
    return runs, np.stack([t[0] for t in traces]), [t[1] for t in traces]


def simulate(model, idx, scale, offset, obs, q, dq, predict, seeds, support_diff, archive_wrist):
    frames = len(obs)
    runs, latest, dropped = scenarios(frames, seeds)
    count = len(runs)
    has_local = np.array([r[2] for r in runs])
    age = np.arange(frames) - latest
    use_local = has_local[:, None] & (age > 1)
    data = [mj.MjData(model) for _ in runs]
    for d in data:
        d.qpos[:] = q[0]
        d.qvel[:] = dq[0]
        mj.mj_forward(model, d)
    wrist = model.body("left_wrist_yaw_Link").id
    reference = mj.MjData(model)
    desired = np.empty((frames, 3))
    wrists = np.empty((count, frames, 3))
    issued = np.empty((frames, count, 7))
    previous = np.tile(obs[0, 131 + idx], (count, 1))
    for t in range(frames):
        x = np.tile(obs[t], (count, 1))
        x[:, 73 + idx] = np.stack([d.qpos for d in data]) - offset
        x[:, 102 + idx] = np.stack([d.qvel for d in data])
        x[:, 131 + idx] = previous
        issued[t] = predict(x)[:, idx]
        idx_used = np.where(use_local[:, t], t, latest[:, t])
        previous = issued[idx_used, np.arange(count)]
        targets = offset + scale * previous
        for i, d in enumerate(data):
            d.ctrl[:] = targets[i]
            mj.mj_step(model, d, nstep=4)
            mj.mj_kinematics(model, d)
            wrists[i, t] = d.xpos[wrist]
        reference.qpos[:] = q[t + 1]
        mj.mj_kinematics(model, reference)
        desired[t] = reference.xpos[wrist]
    assert np.isfinite(wrists).all()
    assert all(not any(w.number for w in d.warning) for d in data)
    fk_error_mm = 1000 * np.linalg.norm(desired - archive_wrist, axis=1).max()
    print(f"Maximum kinematic discrepancy with archived torso-frame reference: {fk_error_mm:.4f} mm")
    matched = 1000 * np.linalg.norm(wrists - wrists[0:1], axis=2)
    target = 1000 * np.linalg.norm(wrists - desired, axis=2)
    for i, (profile, seed, local) in enumerate(runs):
        yield dict(profile=profile, seed=seed, receiver="fallback" if local else "hold",
                   drops=dropped[i], mean_age_ms=20 * age[i].mean(), max_age_ms=20 * age[i].max(),
                   local_pct=100 * use_local[i].mean(), rms_to_fresh_mm=np.mean(matched[i]**2)**0.5,
                   p95_to_fresh_mm=np.quantile(matched[i], 0.95), rms_to_target_mm=np.mean(target[i]**2)**0.5,
                   rms_support_agree_mm=np.mean(matched[i, ~support_diff]**2)**0.5,
                   rms_support_differ_mm=np.mean(matched[i, support_diff]**2)**0.5,
                   fk_max_mm=fk_error_mm)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(2)
    a3 = args.archive / "robots/a3"
    model, names, scale, offset = arm_plant(a3, json.loads((a3 / "config/robot_parameters.json").read_text()))
    manifest = json.loads((a3 / "target/motion.manifest.json").read_text())
    idx = np.array([manifest["joint_names"].index(name) for name in names])
    with np.load(a3 / "training_inputs/CURRENT_REPLAY.npz") as replay, np.load(a3 / "target/motion.npz") as ref:
        obs = replay["observations"]
        assert np.array_equal(replay["source_frame"], np.arange(7409))
        assert np.array_equal(obs[:, :29], ref["joint_pos"][:-1])
        assert np.allclose(obs[0, 73 + idx] + offset, ref["joint_pos"][0, idx], atol=1e-6)
        q, dq = ref["joint_pos"][:, idx], ref["joint_vel"][:, idx]
        with np.load(args.archive / "robots/g1/target/motion.npz") as g1:
            support_diff = np.any(ref["planned_contact"][1:] != g1["planned_contact"][1:], axis=1)
        assert support_diff.sum() == 418
        wrist, torso = [manifest["body_names"].index(b) for b in ("left_wrist_yaw_Link", "torso_Link")]
        archive_wrist = np.empty((len(obs), 3))
        displacement = ref["body_pos_w"][1:, wrist] - ref["body_pos_w"][1:, torso]
        inverse = ref["body_quat_w"][1:, torso].astype(float)
        inverse[:, 1:] *= -1
        for local, vector, quat in zip(archive_wrist, displacement, inverse):
            mj.mju_rotVecQuat(local, vector.astype(float), quat)
        rows = []
        for label, path in [("initial", "training_inputs/resume.pt"), ("export", "models/final.pt")]:
            predict = policy(a3 / path)
            if label == "initial":
                assert np.max(np.abs(predict(obs) - replay["teacher_mean"])) < 1e-4
            rows.extend(dict(actor=label, **row) for row in simulate(
                model, idx, scale, offset, obs, q, dq, predict, args.seeds, support_diff, archive_wrist))
    args.output.mkdir(exist_ok=True, parents=True)
    with (args.output / "arm_results.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} rollouts, {len(obs)} control intervals per rollout")


if __name__ == "__main__":
    with torch.no_grad():
        main()
