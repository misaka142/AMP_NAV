# X2 下蹲与后仰修正

新任务为 `CHE-X2-AMP-Posture-v1`，读取 `data/motions/x2_ultra_v4` 的 38 个片段。原任务 `CHE-X2-AMP-Posture-v0` 保留供对照。新实验在仓库根目录启动，旧的 `outputs/x2_v4/run_6f6ff16` 是历史代码快照。

## 已测到的现象

V4 第 2500 轮在 Isaac Sim 平地回放，去除起步 1 秒后，直行的骨盆、腰关节、躯干平均俯仰角为 −12.0°、−18.0°、−30.0°，左移为 −11.2°、−18.0°、−29.2°。负号表示后仰。使用躯干四元数独立测量整体俯仰。在同一旧策略上仅把腰部 PD 目标限制在 ±0.314 弧度后，直行仍后仰约 30°。

0.38 米原地下蹲的 2 秒保持段，骨盆实际平均 0.505 米，平均膝角 86.4°，对应示范膝角 112°。旧有效高度奖励的误差尺度约为 12 厘米。常规下蹲重置还要求前进速度至少 0.20 米/秒，目标高度最低 0.46 米。参考重置可以见到更低的示范，但只取一帧指令。

## 新任务

- 从默认站姿开始且抽到下蹲的训练环境，等概率采样原地和移动两组指令，分别覆盖 0.38～0.52 米和 0.40～0.52 米的离散目标。一个周期 8 秒，下降和上升各 1.9 秒，中间保持约 2.2 秒。仅在训练包装器挂接动作库时启用。普通回放仍可直接指定指令。
- 参考重置约占 30%，保持起点指令。对旧过渡片段中仍标记为直立但骨盆低于指令超过 1.5 厘米的帧，使用该帧的骨盆高度。原数据不变。
- 按指令高度连续调整躯干、骨盆及腰部的允许前倾区间，同时惩罚腰部过度驱动和屈膝不足。原地强调双脚稳定，移动保留交替支撑和前进奖励。高度误差、过度俯仰及挪脚也会降低 AMP 风格奖励。判别器输入仍为 522 维。
- 策略最后一维为 `clip((实测骨盆高度 - 目标高度) / 0.10, -3, 3)`。策略 102 维，价值网络 111 维，29 个动作。必须从头训练。旧 101 维模型继续用 v0 评估。接入其他回放器时使用 `height_error=True`，腰部俯仰 PD 目标限制在 ±0.314 弧度，上一动作使用限幅后的动作值。尚未适配真机。

## Windows 本地 PowerShell

在现有环境中复核新任务的奖励排序、指令周期、NumPy 与 PyTorch 观测一致性、专家库窗口和 CPU 更新。以下测试需要本地 V4 动作库。

```powershell
Set-Location D:\robot\rework\CHE
$env:CHE_X2_BANK = 'data/motions/x2_ultra_v4'
& 'D:\anaconda\envs\DRL_env\python.exe' -m pytest -q tests/test_x2_posture.py tests/test_x2_motion_bank.py tests/test_x2_amp_progress.py tests/test_amp_walking.py tests/test_che_full_pipeline.py::test_04_observation_builder_isomorphism
Remove-Item Env:CHE_X2_BANK
```

以下由使用者执行，只暂存本次训练修正、测试和本文档。先检查暂存列表，已有的其他改动应另行处理。

```powershell
git add -- source/che_lab/che_lab/core/obs_builder.py source/che_lab/che_lab/core/walking_reward.py source/che_lab/che_lab/core/x2_posture.py source/che_lab/che_lab/tasks/__init__.py source/che_lab/che_lab/tasks/amp_runner_cfg.py source/che_lab/che_lab/tasks/direct_nav_env.py tests/test_x2_posture.py docs/X2_posture_v1.md
git diff --cached --stat
git commit -m "Train X2 squat depth and penalize backward torso pitch in Posture v1"
git push origin main
```

## Linux 服务器 SSH 终端（Bash）

由使用者在干净的 main 分支拉取代码，校验已单独上传的 V4 动作库，再创建独立会话。

```bash
cd ~/YXM/CHE
git status -sb
git pull --ff-only origin main
(cd data/motions/x2_ultra_v4 && sha256sum --quiet -c SHA256SUMS)
tmux new -s che_x2_posture_v1
```

在新会话选择可用的物理 GPU。以下是待验证的 64 环境、10 轮短测。登记入口须在当前终端可用，按提示由本人认证。登记工具缺失时先联系管理员恢复入口。

```bash
cd ~/YXM/CHE
nvidia-smi
read -rp 'Physical GPU ID: ' gpu
source ~/YXM/env.sh "$gpu"
export LD_PRELOAD="$CONDA_PREFIX/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
export LD_LIBRARY_PATH="$HOME/miniconda3/pkgs/libglu-9.0.3-h5888daf_1/lib:$LD_LIBRARY_PATH"
command -v trainreg && trainreg balance --name-id yexiaoming --json
```

确认账户可用后再运行。可见卡映射为 cuda:0。短测应加载 38 段、12,692 个窗口，观察损失和新指标是否有限。短测仅验证启动、训练更新和导出。通过后重新登记正式实验，将环境数调整到已验证资源可支持的数量，将轮数改成 2500。

```bash
trainreg run -- python -u scripts/train_amp.py \
  --task CHE-X2-AMP-Posture-v1 --num_envs 64 --max_iterations 10 \
  --device cuda:0 --rldevice cuda:0 --seed 42 --headless
```

日志位于 `outputs/logs/che_x2_posture_v1_29dof`。观察 `Episode/gait/` 下的 `deep_height_error_m`、`planted_double_support`、`upright_back_deg`、`side_back_deg`、`waist_limit_fraction` 和 `waist_overdrive`。子集为空时均值记作零，需结合 `deep_fraction` 检查低姿覆盖率。最后用同样的 7 档高度、左右侧移与直行指令复测，并检查抬脚、滑步和提前终止情况。
