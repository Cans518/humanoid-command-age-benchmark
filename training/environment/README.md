# Isaac 运行环境

训练与评估使用 Python 3.10、Isaac Sim 4.5.0.0、Isaac Lab v2.1.0、Torch 2.5.1+cu121 和 RSL-RL 2.3.1。Linux 主机需要能工作在 CUDA 和 Vulkan 下的 NVIDIA 驱动。Isaac Sim 和 Isaac Lab 安装在接收方环境中。以下命令从交付包根目录执行。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip wheel 'setuptools<81'
python -m pip install   --extra-index-url https://pypi.nvidia.com   --extra-index-url https://download.pytorch.org/whl/cu121   -r environment/isaaclab-installed.freeze

git clone --branch v2.1.0 https://github.com/isaac-sim/IsaacLab.git .deps/IsaacLab
git -C .deps/IsaacLab checkout 21f7136325136ca3f6ca4e0a8125edffe5c24f7e
python -m pip install --no-deps --no-build-isolation   -e .deps/IsaacLab/source/isaaclab   -e .deps/IsaacLab/source/isaaclab_assets   -e .deps/IsaacLab/source/isaaclab_mimic   -e .deps/IsaacLab/source/isaaclab_rl   -e .deps/IsaacLab/source/isaaclab_tasks
```

阅读并接受 Isaac Sim 的许可后，可以在无界面运行的 shell 中设置 `OMNI_KIT_ACCEPT_EULA=YES`。多显卡 ICD 的机器按自己的 NVIDIA Vulkan 配置设置 `VK_DRIVER_FILES`，也可使用 `VK_ICD_FILENAMES` 指向同一 ICD。交付包中的运行路径基于解压根目录解析。

`isaaclab-installed.freeze` 记录实际运行环境的 Python 包版本。`isaaclab-requirements.lock` 留作依赖解析参考。BeyondMimic 由入口从 `vendor/whole_body_tracking` 加载。G1 编译资产的 `config.yaml` 作为原始转换配置的校验基准保存，其中的源路径只作记录。运行时从包内的 URDF 和 USD 读取。
