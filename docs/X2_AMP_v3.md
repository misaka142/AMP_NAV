# 灵犀 X2 多姿态 AMP 第三版训练

目标任务为 `CHE-X2-AMP-Posture-v0`，使用 29 个受控关节和现有 28 段 X2 v2 动作。保留原有策略输入和动作顺序。旧模型仍可回放，新判别器需要从零训练。

## 设计来源与本项目选择

- [Isaac Lab v2.3.0 G1 配置](https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/g1/rough_env_cfg.py)使用双足单支撑时间和接触滑移项。[对应奖励实现](https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/mdp/rewards.py)在平移指令较小时关闭迈步激励。X2 采用 0.12 m/s 平移阈值，连续双脚着地前 0.22 秒留作换脚时间，随后逐渐扣分，0.50 秒后达到每步 0.22 的上限。
- [Isaac Lab Humanoid AMP](https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/source/isaaclab_tasks/isaaclab_tasks/direct/humanoid_amp/humanoid_amp_env.py)使用关键肢体位置、历史观测和参考动作初始化。[NVIDIA ASE](https://github.com/nv-tlabs/ASE/blob/main/ase/env/tasks/humanoid_amp.py)为参考动作和策略构造对应的时间窗口。这里在训练加载器已挂接时，约 30% 的重置从参考帧及对应指令开始，其他从默认站姿开始。普通 Gym 回放不挂接动作库，仍从站姿开始。
- [MimicKit AMP](https://github.com/xbpeng/MimicKit/blob/main/mimickit/learning/amp_agent.py)分开配置任务奖励、判别器奖励及其尺度。本项目保留最小二乘判别器。任务与风格各乘 0.5，风格原始系数 2.0。平移时，风格项再按最近 0.4 秒沿指令的净位移和有效单脚支撑缩放。原地不前进时只保留 5%，滑行、跳跃和反向运动难以拿到完整奖励。这些系数是待检验的 X2 实验参数。

每帧从原有 71 维扩展为 87 维。新特征包括左右踝在航向坐标系中的相对位置、地面速度、相对平地的高度和连续支撑估计。参考和仿真使用相同的几何与速度估计，避免判别器直接识别数据来源。实际任务的接触判定仍使用竖直力大于 10 N。该高度定义针对当前平地和 X2 脚踝离地基准 73 mm。

以 50 Hz 采样，判别器拼接 (t−8, t−4, t) 和 (t−7, t−3, t+1)，6 个时刻覆盖 0.18 秒。各参考片段独立取样。重置或历史不足时保留 PPO 任务更新，屏蔽该步的风格奖励和判别器样本。

## Windows 本地 PowerShell

在现有 DRL_env 中执行以下检查，验证奖励排序、动作库与历史索引、部分环境重置和 CPU 上一次 PPO 与判别器更新。无需重生成数据。

```powershell
Set-Location 'D:\robot\rework\CHE'
& 'D:\anaconda\envs\DRL_env\python.exe' -m pytest -q tests/test_amp_walking.py tests/test_x2_amp_progress.py tests/test_x2_motion_bank.py
```

## Linux 服务器 SSH 终端（Bash）

先检查分支和工作区。若有本地修改，先确认其用途并保存。以下拉取操作由使用者执行，只允许快进更新。保留当前动作库。

```bash
cd ~/YXM/CHE
git status -sb
```

确认分支为 main 且工作区干净后，拉取并检查数据量、卡上进程和会话。动作库应为 28 个 NPZ。

```bash
git pull --ff-only origin main && git log -1 --oneline
find data/motions/x2_ultra -maxdepth 1 -name '*.npz' | wc -l
nvidia-smi
tmux ls
```

选定可用 GPU 后创建独立会话。已有该会话时使用 `tmux attach -t che_x2_v3`。

```bash
tmux new -s che_x2_v3
```

在新会话中按提示输入分配给你的物理卡号。确认 Python 位于 yxm_fusion，CUDA_VISIBLE_DEVICES 与输入一致。登记工具需使用管理员提供的入口。如果找不到工具、资格查询失败或显示未获准登记，先处理登记问题。

```bash
cd ~/YXM/CHE
read -rp 'Physical GPU ID: ' gpu
source ~/YXM/env.sh "$gpu"
command -v python
command -v trainreg && trainreg balance --name-id yexiaoming --json
```

先跑 64 个环境、10 轮短测。看到交互提示后由你本人在终端隐藏输入密钥并确认启动。请保留登记进程为训练的直接父进程。

```bash
trainreg run -- python -u scripts/train_amp.py \
  --task CHE-X2-AMP-Posture-v0 --num_envs 64 --max_iterations 10 \
  --device cuda:0 --rldevice cuda:0 --seed 42 --headless
```

预期日志为 `[AMP] 28 clips, 9134 windows, 522 discriminator inputs, offsets (8, 4, 0)`，迭代持续更新且损失有限。10 轮用于检查运行路径，不能证明学会了走路。原先两帧的判别器只有 142 维，不要指定旧的 `--resume_ckpt`。

短测通过后复查 GPU 与额度，再次认证，启动 2048 个环境的 600 轮独立实验。每 200 轮保存一次。用 Ctrl+B 再按 D 分离会话。

```bash
trainreg run -- python -u scripts/train_amp.py \
  --task CHE-X2-AMP-Posture-v0 --num_envs 2048 --max_iterations 600 \
  --device cuda:0 --rldevice cuda:0 --seed 42 --headless
```

## 如何验收

在 `outputs/logs/che_x2_posture_5d_29dof/<本次时间戳>/` 检查日志。观察 TensorBoard 的 `Episode/gait/` 下列指标。

| 指标 | 解释 |
|---|---|
| along_mps、speed_error_mps | 0.4 秒内的指令方向均速及平面速度误差，单位 m/s |
| stalled | 平移指令下，窗口填满但沿指令速度不足目标 20% 的样本占全体样本的比例 |
| long_double_support、single_support、flight | 长时间双支撑、单支撑和双脚腾空占比 |
| steps_per_s、slip_excess_mps | 有效交替步频与支撑脚踝超出 0.1 m/s 的速度总和 |
| style_gate | 乘到风格奖励上的运动系数，重置和缺历史的屏蔽另计 |

优先比较默认站姿起步的直行 0.50 m/s、蹲走 0.35 m/s、左移 0.30 m/s。每段 8 秒，略去第 1 秒后计算速度和接触。若总回报上涨而步频仍接近零、双脚持续支撑或腾空回升，应先复查视频和指标再决定是否加长训练。
