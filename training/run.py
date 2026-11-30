#!/usr/bin/env python3
"""启动交付包的最终模型评估与最后一轮续训。

在 Isaac Lab Python 环境中执行。路径按解压根目录解析。
默认采用归档的训练参数，--smoke 仅运行低成本入口检查。
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent


def training_command(robot, directory, output, device, smoke):
    reference = directory / "target/motion.npz"
    starting_weights = directory / "training_inputs/resume.pt"
    common = ["--headless", "--device", device]
    if robot == "a3":
        return [
            "--reference", str(reference), "--warmstart", str(starting_weights),
            "--output", str(output), "--iterations", str(1 if smoke else 200),
            "--num-envs", str(16 if smoke else 2048), "--seed", "20261124",
            "--max-seconds", "650", "--save-every", str(1 if smoke else 100),
            "--learning-rate", "0.00015", "--schedule", "fixed",
            "--normalizer-prior", "100000000", "--reward-profile", "precision_landmarks",
            "--sampling-profile", "reached", "--anchor-scope", "single_off",
            "--retention-dataset", str(directory / "training_inputs/CURRENT_REPLAY.npz"),
            "--retention-weight", "2.0", "--preserve-exploration", "--resume-optimizer", *common,
        ]
    return [
        "--motion-file", str(reference), "--resume", str(starting_weights),
        "--output-dir", str(output), "--iterations", str(1 if smoke else 125),
        "--num-envs", str(16 if smoke else 4096), "--seed", "20261118",
        "--max-seconds", "1700", "--num-mini-batches", "4",
        "--save-interval", str(1 if smoke else 125), "--leg-profile", "leg-and-feet-position",
        "--pose-objective", "--stability-profile", "contact-balance-entry",
        "--support-refinement", "balanced-landing", "--balance-observation", "--entry-curriculum",
        "--push-scale", "0", "--scope-approved-rewards", "--upper-position-objective",
        "--quality-profile", "upper-pose", "--quality-profile", "core-upper-pose",
        "--quality-profile", "core-upper-light", "--quality-profile", "steady-support-mild", *common,
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("robot", choices=("a3", "g1"))
    parser.add_argument("action", choices=("train", "evaluate"))
    parser.add_argument("--output", type=Path, required=True, help="新的输出目录")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--checkpoint", type=Path, help="评估时覆盖交付权重路径")
    parser.add_argument("--independent", action="store_true", help="A3 独立单环境评估与 200 Hz 接触采样")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.independent and (args.robot != "a3" or args.action != "evaluate"):
        parser.error("--independent 仅用于 a3 evaluate")
    if args.checkpoint is not None and args.action != "evaluate":
        parser.error("--checkpoint 仅用于 evaluate")
    directory = ROOT / "robots" / args.robot
    output = args.output.resolve()
    if output.exists():
        parser.error("--output 必须指向一个新目录")
    env = os.environ.copy()
    command = [sys.executable, str(directory / "src" / (args.action + ".py"))]
    if args.action == "train":
        command += training_command(args.robot, directory, output, args.device, args.smoke)
        subprocess.run(command, cwd=ROOT, env=env, check=True)
        if args.robot == "a3":
            result = json.loads((output / "result.json").read_text())
            required_updates = 1 if args.smoke else 200
            if result["ppo_updates"] != required_updates:
                raise RuntimeError(f"A3 续训提前停止：{result}")
            subprocess.run([
                sys.executable, str(directory / "src/finalize.py"),
                "--baseline", str(directory / "training_inputs/resume.pt"),
                "--trained", str(output / f"ppo_{required_updates:04d}.pt"),
                "--output", str(output / "final_policy.pt"),
            ], cwd=ROOT, env=env, check=True)
        else:
            result = json.loads((output / "training_result.json").read_text())
            required_updates = 1 if args.smoke else 125
            if result["this_process"]["ppo_updates"] != required_updates:
                raise RuntimeError(f"G1 续训提前停止：{result}")
        return

    name = "evaluation_independent.json" if args.independent else "evaluation.json"
    plan = json.loads((directory / "config" / name).read_text())
    if args.checkpoint:
        plan["checkpoints"][0]["path"] = str(args.checkpoint.resolve(strict=True))
    if args.smoke:
        plan["cases"] = [dict(plan["cases"][0], steps=25)]
    output.parent.mkdir(parents=True, exist_ok=True)
    plan_file = output.with_name(output.name + ".plan.json")
    with plan_file.open("x") as file:
        json.dump(plan, file, indent=2)
    command += ["--plan", str(plan_file), "--output", str(output),
                "--headless", "--device", args.device]
    if args.independent:
        command += ["--record-substep-contacts"]
    subprocess.run(command, cwd=ROOT, env=env, check=True)
    if args.robot == "a3":
        evaluation = output / plan["checkpoints"][0]["label"]
        subprocess.run([sys.executable, str(directory / "src/precision_metrics.py"), str(evaluation)],
                       cwd=ROOT, env=env, check=True)
        if args.independent:
            subprocess.run([sys.executable, str(directory / "src/summarize_substep_support.py"),
                            str(evaluation)], cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
