"""生成 A3 最终推理权重。输入为原续训起点与最后一次 PPO 存档。

使用相同观测归一化和共享层的两个模型，对最后一层权重及偏置插值。
固定采用已验证的 40% 改变量。输出为评估用权重。
"""
import argparse
import json
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--trained", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    start = torch.load(args.baseline, map_location="cpu", weights_only=False)
    end = torch.load(args.trained, map_location="cpu", weights_only=False)
    for name, tensor in start["obs_norm_state_dict"].items():
        assert torch.equal(tensor, end["obs_norm_state_dict"][name]), name
    before, after = start["model_state_dict"], end["model_state_dict"]
    outputs = {"actor.6.weight", "actor.6.bias"}
    for name in before:
        if name.startswith("actor.") and name not in outputs:
            assert torch.equal(before[name], after[name]), name
    state = dict(before)
    for name in outputs:
        state[name] = torch.lerp(before[name], after[name], 0.4)
    with args.output.open("xb") as file:
        torch.save({
            "model_state_dict": state,
            "obs_norm_state_dict": start["obs_norm_state_dict"],
            "privileged_obs_norm_state_dict": start["privileged_obs_norm_state_dict"],
            "infos": {"fraction_of_fine_tuning_delta": 0.4, "inference_only": True},
        }, file)
    print(json.dumps({"final_checkpoint": str(args.output)}))


if __name__ == "__main__":
    main()
