# X2 空场 3 米走停

任务 `CHE-X2-Nav-GTrXL-v0` 先训练直立接近与停车。起点为各环境原点，目标为前方 3 m，时限 16 s。保留原有 Posture-v2 入口与权重。该阶段没有门、梁或立柱，也没有真机控制接口。

## 数据流和验收

- `tasks/x2_nav_env.py` 在 `head_pitch_link` 挂载 IsaacLab [TiledCamera](https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/source/isaaclab/isaaclab/sensors/camera/tiled_camera.py)，读取轴向深度。按 [DirectRLEnv](https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/source/isaaclab/isaaclab/envs/direct_rl_env.py) 的先判终止、再算奖励、再自动重置的顺序，在重置前记录结果。物理、动作和渲染频率分别为 200、50、10 Hz。
- `core/x2_nav.py` 按 URDF 的 rgbd_head_front 平移和局部 +Z 光轴假设设置约 40° 下俯。水平视场约 90°，64×40 方形像素，上下各补 4 行。仅将 0.15 至 6 m 有限深度除以 6，第二通道为有效掩码。默认延迟 1 个控制步、3% 丢帧、1.5% 随机空洞。时间戳按仿真渲染步记录，未测量 RTX 管线实际延迟。真机内外参、机身自遮挡与时间同步仍待核验。
- 前 101 维状态依次为角速度×0.25、重力投影、骨盆高度、29 维关节相对位置、关节速度×0.05、上次执行动作、目标距离与方向余弦和正弦、上次视觉更新以来的局部位移及偏航增量、帧龄。首帧前帧龄为 −1。新版增加相对初始航向的正弦及余弦减 1，共 103 维。仿真使用根位姿代替里程计与高度估计。旧版模型仍只读取前 101 维。
- 首轮各环境几乎同步制动，逐段更新整套网络损害了起步时的平衡。新版从合格教师轨迹拟合剩余纵向距离到速度和高度的分段线性关系，折入首层，固定迁移的身体反馈权重。视觉、记忆和当前状态经过可训练的线性层修正同一动作头。蒸馏每 50 步截断梯度，按有效样本数累积整轮梯度后再更新。该初始化针对空场直线，不能据此认定视觉已学会避障。
- `modules/nav_gtrxl.py` 使用 128 维 CNN 和两层四头 GTrXL。每个环境缓存最近 32 个视觉时刻，各自重置。当前状态直达 50 Hz 动作头。按 Posture-v2 关节顺序限幅，腰部 yaw、roll、pitch 依次限制在 ±0.35、±0.24、±0.314 rad，头部两关节由原控制器保持零位。
- 教师使用冻结的 Posture-v2 第 2500 轮权重，载入前核对完整 SHA-256。以 0.5 m/s 接近，余距首次不超过 0.62 m 时用 80 步减速，停止后不再加速。该制动距离是仿真初值。教师的 104 维输入含五维指令，不送入学生。
- 到达半径 0.28 m，骨盆高度至少 0.58 m、重力投影 z 小于 −0.95。最近 10 步水平速度模长均值至多 0.05 m/s，偏航变化率绝对值均值至多 0.10 rad/s。连续满足 150 步才完成。离开条件重新计时，跌倒和超时优先。直立判据是本阶段采用的代理量。
- 只采纳首次回合成功、足部支撑期平均滑速低于 0.25 m/s、峰值水平速度低于 1.2 m/s、可用视觉覆盖超过 90% 的教师轨迹。帧龄超过 0.2 s 视为不可用。没有合格轨迹会在记录诊断后停止。阈值需要根据原生回放复核。
- `storage/nav_sequence.py` 和 `algorithms/nav_learning.py` 保留连续 50 步、只在视觉送达时保存图像。蒸馏跨段传递已截断梯度的记忆，PPO 按环境打乱片段并从采样起始记忆重放。V4 38 段动作按 8、4、0 步偏移拼成 261 维，AMP 判别器读取相邻两个窗口共 522 维。PPO 复用教师判别器初值和固定归一化统计，再用 V4 及学生轨迹更新判别器。

## Windows 本地 PowerShell

在 CHE 仓库根目录用既有 DRL_env 执行接口回归。最后一项需要本机教师快照、V4 动作库，缺失时会跳过。优化器测试使用合成环境接口，无法证明 Isaac Sim 场景已可运行。

```powershell
& 'D:\anaconda\envs\DRL_env\python.exe' -m pytest -q tests/test_x2_nav.py
```

以下两次教师动力学试验都采用 500 Hz 物理和 50 Hz 显式 PD 目标更新。第二次仅在内存中把接触时间常数改为 5 ms，原 MJCF 保持不变。`--output` 分开保存逐步 CSV、采集时刻的关节与深度 NPZ、结果 JSON。退出码 1 表示未通过或运行出错，查看终端和 summary.json 区分。下载学生后可附加 `--student` 指定导航 .pt 检查点。

```powershell
& 'D:\anaconda\envs\DRL_env\python.exe' scripts/sim2sim/run_x2_nav.py --output outputs/x2_nav_gtrxl/mujoco_baseline
& 'D:\anaconda\envs\DRL_env\python.exe' scripts/sim2sim/run_x2_nav.py --output outputs/x2_nav_gtrxl/mujoco_5ms --contact_time 0.005
```

初次本地试验使用相同的 0.62 m 触发点。默认 20 ms 接触参数下，最近余距 0.082 m，8.06 s 跌倒。5 ms 对照在 10.70 s 达成连续 3 s 停稳，终点误差 0.150 m。每组只测一次，结果对接触参数敏感。该教师不使用深度，不能据此推断学生或 Isaac Sim 表现。

## Linux 服务器 SSH 终端（Bash）

先进入项目目录检查 main 分支、环境和资源。快进拉取仅在工作区无冲突时执行。检查数据校验无报错，现有环境包含 Isaac Sim、IsaacLab、PyTorch 以及录像使用的 imageio-ffmpeg。使用本人账户公开查询训练准入，确认有可用 GPU 和足够磁盘空间。

```bash
cd "$HOME/YXM/gowork" && cd "$HOME/YXM/CHE" || exit 1
git status -sb
git pull --ff-only origin main
(cd data/motions/x2_ultra_v4 && sha256sum --quiet -c SHA256SUMS)
df -h .
nvidia-smi
tmux new -s x2-nav-gtrxl
```

在新 tmux 会话执行以下命令。核对 python 路径属于 yxm_fusion，教师哈希应以 ca187aa7ced19f73 开头。程序也会查找 `outputs/x2_posture_v2_2500/model_2500.pt`，两者均找不到时用 `--teacher_ckpt` 指向相同快照。

```bash
cd "$HOME/YXM/gowork" && cd "$HOME/YXM/CHE" || exit 1
conda activate yxm_fusion
command -v python
sha256sum outputs/logs/che_x2_posture_v2_29dof/2026-12-21_12-11-47/model_2500.pt
```

在已分配且空闲的可见设备 0 上做首次短测。如果分配了其他卡，同步调整两个 device 参数。`--enable_cameras` 开启头部渲染，`--nav_video` 保存环境 0 的外部回放，`bc` 采集并筛选示范后执行两遍蒸馏，最后学生独立控制。每次均由本人在远程终端隐藏认证并确认启动，保持登记程序为前台父进程。

```bash
trainreg run -- python -u scripts/train_amp.py --task CHE-X2-Nav-GTrXL-v0 --nav_stage bc --num_envs 64 --max_iterations 2 --device cuda:0 --rldevice cuda:0 --seed 42 --headless --enable_cameras --nav_video
```

检查终端打印的 `[nav]` 目录，位于 `outputs/logs/che_x2_nav_gtrxl_v0/`。先看 teacher_episodes.csv、teacher.mp4 和 rollout.pt，确认真实深度、时间戳与制动。rollout.pt 的 images 按片段步号索引，stamps 是全局采集步号，帧龄在 states 最后一列。第 i 列只使用 accepted_lengths[i] 之前的样本。失败回合与自动重置后的尾部不参与蒸馏。再看 training.csv、bc_2.pt、student_episodes.csv、student.mp4 和 navigation.json。

确认示范、学生闭环和资源占用后再试 PPO。下面的 read 接收本人选择的学生权重路径，`--resume_ckpt` 指向该文件，20 轮各采 50 个控制步，覆盖至少一个完整时限。首次转入 PPO 的探索标准差为 0.03，学习率为 0.00001。价值网络读取已切断梯度的融合特征，避免随机初始化的价值函数干扰步态。登记服务器每次重启都须重新登记。相同阶段续训时恢复优化器和迭代次数，仿真从新回合开始。

```bash
read -r -p '学生 bc_2.pt 绝对路径 ' student
test -f "$student" && trainreg run -- python -u scripts/train_amp.py --task CHE-X2-Nav-GTrXL-v0 --nav_stage ppo --resume_ckpt "$student" --num_envs 64 --max_iterations 20 --device cuda:0 --rldevice cuda:0 --seed 42 --headless --enable_cameras
```

后续用 `--nav_stage eval`、所选 `--resume_ckpt`、`--num_envs 20` 和固定种子做独立评测。逐回合核查终点、跌倒和停稳，至少 19/20 后再进入单障碍阶段。并行空场的初态相同，需记录随机种子和传感器扰动，不能把重复试验当作场景泛化证据。下一阶段再验证真实碰撞、低梁与门框的可见性、显式记忆 ONNX 导出及部署接口。
