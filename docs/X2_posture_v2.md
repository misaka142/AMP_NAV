# X2 Posture v2 腰部侧倾与蹲走方向修正

新任务为 `CHE-X2-AMP-Posture-v2`，沿用 `data/motions/x2_ultra_v4` 的 38 段专家动作。实验目录为 `outputs/logs/che_x2_posture_v2_29dof`。v0、v1 和 G1 仍使用原有接口。v2 需要从头训练，旧的 102 维权重使用 v1 回放。

## 第 2500 轮回放与原始示范

基线来自 Posture-v1 的 `2026-12-21_00-16-57/model_2500.pt`。对照的是训练实际读取的 V4 NPZ，含合成示范与重定向动捕。躯干采用 `torso_link` 世界四元数的 ZYX 欧拉角，腰部取规范关节顺序中的 yaw、roll、pitch。直立和侧移去除起步 1 秒。蹲走统计最低高度指令附近的帧，偏航统计整段骨盆航向展开后的净变化。正负号表示旋转方向。

| 基线回放 | V4 比对片段 | 躯干横滚均值 | 腰横滚均值 | 腰扭转均值 | 全段偏航 |
|---|---|---:|---:|---:|---:|
| 直行 0.50 m/s | upright_forward_50 | +18.5° | +16.3° | +0.8° | +6.9° |
| 左移 0.30 m/s | sidestep_left | −5.3° | −5.7° | +0.9° | −15.6° |
| 右移 0.30 m/s | sidestep_right | −5.8° | −5.4° | −2.1° | +3.9° |
| 行进中降到 0.49 m 再起身 | crouch_walk_normal、crouch_transition_mid | +33.9° | +27.8° | −21.9° | −187.3° |
| 行进中降到 0.40 m 再起身 | crouch_transition_40 | +19.6° | +17.7° | −26.4° | −330.1° |

表内数字来自 v1。对应的上述专家片段横滚、腰扭转与全段偏航均接近 0°。0.49 m 的自定义切换在库中没有完全相同的速度、高度和时序，采用 0.495 m 蹲走与 0.51 m 切换作近似参照。0.40 m 测试的 480 帧五维指令与示范逐帧一致。低姿保持段的左右肩俯仰角差绝对值平均约 115.9°，对应示范峰值约 5.7°。示范躯干前倾约 33.3°，v1 用 ZYX 分解后约 35.3°。此时主要偏差是向侧面弯腰、扭腰、双臂不对称和偏航。实际动捕 `upright_walk_00` 的腰部摆动峰值约 6°，训练仍然需要允许自然摆动。

本地证据在 `outputs/x2_posture_v1_2500/`。其中 `posture_v1_vs_reference.png` 给出同指令曲线，`v2_pose_audit.csv` 记录分片段测量和姿态项离线重算。未保存的 PD 请求用实测关节角近似，脚速由位置差分估计。CSV 的 cost 仅含姿态扣分，style 为姿态部分的风格乘数，不含判别器输出和步态门控。这些是旧轨迹的评分变化，v2 还没有训练后的回放。

## 训练改动

- v1 对俯仰角给出宽容区间，只通过骨盆重力分量轻罚侧倾。v2 独立计算躯干和骨盆的横滚、前倾，检查腰部横滚、扭转以及双肩前后摆角差。按速度和高度区分深蹲慢走、半蹲行走和渐变阶段的合理前倾。腰部 yaw、roll、pitch 的 PD 目标分别限制在 ±0.35、±0.24、±0.314 rad，超出部分另计代价。软约束和 PD 目标范围都允许摆动。
- v1 的前进方向随当前骨盆一起旋转，机体系 Z 轴角速度在前倾时也会混入其他旋转。v2 从每个环境的初始朝向积分指令转速，在该目标方向下评价地面速度。采用地面航向偏差和低通滤波后的偏差变化率，区分主动转向和持续绕圈。参考帧重置时同步重设航向。
- 策略从 102 维变为 104 维，末两项是 `sin(实际航向−目标航向)` 和 `cos(实际航向−目标航向)−1`。价值网络 113 维。AMP 输入仍是 522 维。保持任务与风格的 0.50 混合系数，把风格系数从 2.0 提到 2.4。前进、支撑和姿态都合格时才能获得完整风格分。
- 训练中约一半普通直立和侧移重置去掉额外的斜向速度和转速，同时保留混合指令。新增 0.49 m / 0.35 m/s 蹲走组合。高度突变按 0.30 m/s 限速，50 Hz 时每步最多 6 mm。原始请求保留在 `commands_5d`，比较执行效果时另记 `_effective_commands()`。单独调用观测不会推进指令。
- 复测时检查 `gait/upright_roll_deg`、`side_roll_deg`、`low_roll_deg`、`low_waist_yaw_deg`、`low_arm_split_deg`、`low_heading_error_deg`、`low_drift_deg_s` 和 `low_fraction`。角度指标记录绝对值，避免左右抵消。还要看高度、单脚支撑、速度、摔倒次数与全段累计偏航。模 360° 的终点误差会掩盖整圈旋转。

## Windows 本地 PowerShell

在已有 DRL_env 环境运行姿态回归、动作库、观测一致性和 AMP 测试。V4 库只读。无需重建或上传数据集。

```powershell
Set-Location D:\robot\rework\CHE
$env:CHE_X2_BANK = 'data/motions/x2_ultra_v4'
& 'D:\anaconda\envs\DRL_env\python.exe' -m pytest -q tests/test_x2_alignment.py tests/test_x2_posture.py tests/test_x2_amp_progress.py tests/test_amp_walking.py tests/test_x2_motion_bank.py tests/test_che_full_pipeline.py::test_04_observation_builder_isomorphism tests/test_che_full_pipeline.py::test_08_policy_export_and_equivalence tests/test_che_full_pipeline.py::test_12_lingxi_x2_deploy_safety_supervisor_and_purity
Remove-Item Env:CHE_X2_BANK
```

本次本地结果为 36 项通过。另用 5 段回放各 400 帧在 CPU 检查观测和奖励计算。没有运行 Isaac Sim 物理仿真或 v2 训练。

由使用者在本地执行以下同步命令。显式列出的八个文件只包含 v2 变更。核对暂存区内容，保留已有数据生成和 V4 测试修改。

```powershell
Set-Location D:\robot\rework\CHE
git add -- source/che_lab/che_lab/core/obs_builder.py source/che_lab/che_lab/core/walking_reward.py source/che_lab/che_lab/core/x2_posture.py source/che_lab/che_lab/tasks/__init__.py source/che_lab/che_lab/tasks/amp_runner_cfg.py source/che_lab/che_lab/tasks/direct_nav_env.py tests/test_x2_alignment.py docs/X2_posture_v2.md
git diff --cached --stat
git commit -m "Align X2 waist, torso and heading with V4 references in Posture v2"
git push origin main
```

## Linux 服务器 SSH 终端（Bash）

由使用者在服务器仓库的 main 分支快进拉取，并检查原有 V4 数据。校验成功时 sha256sum 不输出错误。

```bash
cd ~/YXM/CHE
git status -sb
git pull --ff-only origin main
(cd data/motions/x2_ultra_v4 && sha256sum --quiet -c SHA256SUMS)
```

先按项目规范在已选好 GPU、已激活 yxm_fusion 的 tmux 会话中做短测。以下待服务器验证，64 个环境运行 10 轮，使用可见卡内的 cuda:0。确认输入维数、日志、奖励、损失和导出都正常后再安排正式训练。回放时同样使用 v2 环境，不要复用硬编码 102 维的 v1 录制脚本。

```bash
trainreg run -- python -u scripts/train_amp.py --task CHE-X2-AMP-Posture-v2 --num_envs 64 --max_iterations 10 --device cuda:0 --rldevice cuda:0 --seed 42 --headless
```
