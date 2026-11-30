# A3 与 G1 太极最终交付

交付同一套 0–148.18 秒太极动作在 A3 和 G1 上的最终策略，以及复跑各自最后一轮续训所需的代码、目标动作和固定输入。A3 为正面对比演示使用的 C40blend，G1 为 N13 F1000。

| 机器人 | 直接使用的权重 | 已有仿真记录 | 最后一轮复跑 |
|---|---|---|---|
| A3 | [final.pt](robots/a3/models/final.pt) | 固定 10 个案例完成，独立单环境从 0 秒执行到 148.18 秒。整体动作质量仍待验收。 | 2,048 环境、200 次 PPO 更新，再生成最终输出层 |
| G1 | [final.pt](robots/g1/models/final.pt) 与 [final.onnx](robots/g1/models/final.onnx) | 确认评估的 15 个案例完成，有限案例工程验收通过。 | 4,096 环境、125 次 PPO 更新 |

## 目录

```text
training/
├── README.md
├── run.py                         统一训练与评估入口
├── mocap/                         两个机器人共享的原始人体 BVH
├── robots/
│   ├── a3/
│   └── g1/
│       ├── src/                   最后一轮训练与评估代码
│       ├── target/                实际使用的目标 NPZ 和数据说明
│       ├── models/                最终交付权重
│       ├── training_inputs/       探索状态、优化器等续训输入
│       ├── assets/                机器人仿真资产
│       └── config/                评估计划和已有结果
├── environment/                   Isaac 环境版本与安装步骤
├── vendor/whole_body_tracking/    锁定的 BeyondMimic 任务和 G1 源资产
├── tools/                         仿真资产加载辅助函数
├── SOURCE_LOCK.json               源版本和关键权重指纹
├── VALIDATION.json                交付副本验证记录
└── SHA256SUMS                     包内文件校验清单
```

`mocap/2_TaiJi01_Skeleton0.bvh` 是原始人体动捕。两个 `target/motion.npz` 分别按 A3 和 G1 的关节及刚体顺序保存同一动作，均为 50 Hz、7,410 帧，含第 0 帧和第 7,409 帧。数据清单记录具体顺序。A3 的脚底高度表与目标逐帧对应。G1 同时提供用于最终目标转换的机器人姿态 CSV。复跑直接使用冻结的目标 NPZ，范围从附带的续训起点到最终模型。

`training_inputs/resume.pt` 存的是各自最后一轮的实际起始权重及优化器状态。A3 另外需要训练重置用的入口状态表和经验保持表，这两张小表随包提供。历史实验和运行日志留在项目本地。

## 环境与文件校验

使用 Linux、NVIDIA GPU、Python 3.10、Isaac Sim 4.5.0.0、Isaac Lab v2.1.0、PyTorch 2.5.1+cu121 和 RSL-RL 2.3.1。安装说明见 [环境配置](environment/README.md)。

解压后从包根目录验证文件并运行。输出路径应指向新目录。

```bash
sha256sum -c SHA256SUMS
mkdir -p runs
python run.py a3 evaluate --independent --output runs/a3_independent
python run.py g1 evaluate --output runs/g1_final
```

A3 的 `--independent` 启用单环境完整评估和 200 Hz 接触采样。省略该选项时运行固定 10 案例。G1 评估入口使用最终确认的 15 案例。评估写入 `result.json` 和实际执行轨迹。需要先检查环境时，可在命令末尾加 `--smoke`，以单案例执行 25 步。

## 复跑最后一轮训练

```bash
python run.py a3 train --output runs/a3_reproduction
python run.py g1 train --output runs/g1_reproduction
```

- A3 在 200 次更新时保存 `ppo_0200.pt`。入口随后调用 `finalize.py`，保留续训起点的共享层和归一化，将训练得到的输出层改变量按 40% 合入，生成 `final_policy.pt`。
- G1 在 125 次更新时保存 `added_000125.pt`，并在 `final_export/policy.onnx` 导出 ONNX。最后一轮沿用保存的采样状态和优化器，奖励选项的顺序由入口固定。

评估自己复跑的权重时加 `--checkpoint` 并指定对应输出文件。训练也可加 `--smoke`，调至 16 个环境和一次 PPO 更新。包内提供可直接评估的历史原始权重，训练复跑的权重和表现可能受 GPU、驱动和数值计算顺序影响。

## 来源与验证

交付组装时使用实际执行过的最后一轮源码。调整集中在路径、模块说明、入口封装与 A3 核心奖励辅助函数归并。两套训练入口均在独立临时目录的交付副本完成单次 PPO 更新，并各自使用交付权重完成 25 步仿真评估。既有整段执行结果见各机器人的 `config/`，完整训练预算由上述复跑命令执行。

BeyondMimic 上游许可随源码附带。A3 SONIC 资产许可在 A3 资产目录中。G1 源资产来自固定的 Unitree description 包，许可标识见随包的 `package.xml`。

公开版将 A3 最终权重的训练机路径改为文件名，并将 G1 转换配置的源路径改为相对路径。归档评估记录保留当时使用的 A3 文件指纹。公开副本的指纹见 [SOURCE_LOCK.json](SOURCE_LOCK.json) 和 [SHA256SUMS](SHA256SUMS)。

上游随附声明：[BeyondMimic MIT](vendor/whole_body_tracking/LICENCE) · [Isaac Lab BSD-3-Clause](vendor/whole_body_tracking/LICENSE-IsaacLab) · [A3 资产 Apache-2.0](robots/a3/assets/LICENSE) · [G1 资产包声明](vendor/whole_body_tracking/source/whole_body_tracking/whole_body_tracking/assets/unitree_description/package.xml)。
