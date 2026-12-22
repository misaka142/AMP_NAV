# 灵犀 X2 高摩擦蹲行、动态平衡与传感扰动

## 验证范围

在 Windows 本地使用 MuJoCo 500 Hz 物理仿真、50 Hz 策略、10 Hz 深度流。任务为 X2 从前方目标导航到单根矮梁下方，低姿通过、全身出梁并恢复直立，在目标半径 0.28 m 内连续停稳 3 s。沿用 20 s 时限、原头部保护球、逐物理步碰撞检查、原速度和转速限制。没有验证深蹲过桌、连续障碍、真机或 IsaacLab 训练。

本轮权重位于 `outputs/x2_nav_gtrxl/balance/release/`。目录内有 `student.pt`、`x2_nav.onnx`、`x2_nav.json`、`initialization.json`、逐回合 `results.csv`、分组 `groups.csv`、24 条同条件对照 `paired.csv` 和校准前后对照 `grip_replay.mp4`、`side_replay.mp4`。视频按仿真器记录的关节位置回放，结束后保留末帧。ONNX SHA-256 为 `1563cf3952d1223090987b4585bf0399a5cfd592eba07f636d1ac8a582bbb930`。所有组共享同一个模型。

## 单策略改动

延续[端到端目标导航与视觉下蹲](X2_Nav_EndToEnd.md)的 GoalVisualStudent。103 维本体、相对目标和里程计观测，加深度和有效掩码，直接输出 29 维关节动作。训练前使用旧专家和固定 Posture-v2 快照做一次离线数值校准。推理时无专家、姿态开关、外部速度指令、梁位置、摩擦值、受推标志或特权状态。原始模型仍可用省略 `--balance` 的方式构建。

- 低秩解码器沿 AMP 表征中的速度和高度方向联合调整，修正量分别为 −0.095 和 +0.034。踝俯仰残差权重乘以 1.95，保留关节限幅和 PD 接口。该倍率只作用于解码器的两个残差输出。
- 对视觉投影按 0.58 倍宽度、1.49 m 枢轴重采样，缩短持续低姿时的慢行段。该值只出现在离线权重变换里。训练样本只覆盖一个较窄的梁位置区间，不能外推为任意地点都能自主下蹲。
- 对原 8 个示范首帧加入 0–8% 随机像素空洞与归一化深度噪声，正则最小二乘拟合干净图像的特征，同时保留干净样本。增强样本上的特征 RMSE 从 0.02005 降至 0.00753，干净样本相对原表示的 RMSE 为 0.00751。这是拟合诊断。完整扰动组包含 IMU、关节读数、里程计和时间延迟，闭环结果反映全部改动的共同作用。
- 本地没有执行 PPO 或更新外部依赖。导出比对包含 232 个合成步和 648 个已记录步。PyTorch 与 ONNX 最大动作绝对误差 5.25×10⁻⁶ 以内，记录动作重放误差 3.82×10⁻⁶ 以内。9 个导航测试文件共 72 项通过。

## 如何判定受推恢复

`grip` 的滑动摩擦倍率采自 1.08–1.30，质量、刚度和阻尼分别在基准值 ±5%、±5%、±10% 内波动。骨盆不高于 0.51 m 连续 12–40 步后，注入一次世界系水平速度增量，模长 0.06–0.18 m/s。速度增量不等同于持续外力。显式推搡对照在未开随机动力学时使用 25 步触发延迟。

1. 只有 `push_applied` 为真才算实际受推。`recovery_s` 是首次连续 15 个控制步满足平衡窗口的时刻，最小值 0.30 s。窗口要求投影重力的前后、横向分量绝对值分别小于 0.34 和 0.15，滚转与俯仰角速度合范数小于 1.5 rad/s。
2. `unstable_ticks_1s` 记录受推后首秒内离开窗口的步数。一直稳定时 `rebalanced_at_s` 留空。发生越界后，它表示从注入时刻到最近一次首秒越界后重新连续稳定 15 步的时间。
3. `recovery_progress_s` 要求稳定窗口成立且相对受推前离目标至少近 0.20 m。首秒再次越界时重新计。只有实际受推、稳定推进、完成整条路线才有 `post_push_success=true`。后续跌倒、碰撞、超时仍算失败。无推搡时该字段为空。训练端对启用推搡的回合采用同样的选模标准，配对空场保留原走停判据。

## 实测结果

下表中的数字为完成整条路线的回合数。带推搡的组额外要求通过上述严格判据。标有“新增”的两组共 16 条是在最终校准参数固定后首次使用，其他组包括调参场景和回归对照。初版为 `vision_goal/verified/x2_nav.onnx`。破折号表示本轮未在相同条件下对照旧模型。

| 场景 | 起始种子 | 初版 | 本版 | 子目录 |
|---|---:|---:|---:|---|
| 仅使用原失败组的摩擦倍率 | 3194 | 0/3 | 3/3 | mu |
| 摩擦固定为 1.30 倍 | 4413 | — | 3/3 | hard |
| 高摩擦、动力学变化、随机推搡 | 3194 | 0/3 | 3/3 | oldg |
| 同上，回归组 | 7836 | — | 5/5 | testg |
| 同上，新增 | 29311 | — | 6/6 | freshg |
| 仅强传感扰动 | 34921 | 1/6 | 6/6 | sense |
| field 传感、执行器及摩擦变化 | 20711 | 1/3 | 3/3 | oldf |
| 同上，另一组 | 1736 | — | 5/5 | testf |
| stress 传感、执行器及摩擦变化 | 1807 | 1/3 | 3/3 | stress |
| grip 与 field 同时启用 | 9321 | — | 5/5 | both |
| 同上，回归组 | 45270 | — | 8/8 | newboth |
| 同上，新增 | 68705 | — | 10/10 | fresh |

`field` 含 40 ms 延迟、6% 随机丢帧和 3.5% 像素空洞。`stress` 含 60 ms 延迟、14% 丢帧和 8% 空洞。组合时摩擦由 grip 决定。37 次 grip 及组合测试全部触发推搡且完成任务，首秒内均保持在平衡窗口。稳定推进 0.20 m 用时 0.50–2.28 s。种子 45272 用时 19.98 s，只剩一个控制步的余量。小样本通过率不能当作可靠性保证。

偏向目标 6/6、变梁 6/6、偏向目标与过梁组合 6/6。种子 43 有梁时骨盆最低 0.488 m，头部保护球最小净空 0.033 m，13.92 s 完成。移除横梁后最低 0.636 m。保留横梁并遮掉深度与掩码时撞梁，说明首帧视觉仍是重要依赖。

### 主动扩大冲击的失效边界

| 世界系速度增量 (x, y)，m/s | 起始种子 | 通过 | 子目录 |
|---|---:|---:|---|
| (+0.25, 0)、(−0.24, 0)、(0, +0.24) | 2135、2151、1171 | 各 3/3 | front、back、side |
| (0, −0.45)、(+0.39, +0.12) | 48321 | 各 3/3 | shock、shock2 |
| (0, +0.55)、(0, −0.55) | 82681 | 3/3、1/3，初版各 0/3 | left55、lat55 |
| (0, −0.65)、(0, −0.80) | 82681 | 各 0/3 | lat65、lat80 |
| (−0.60, 0)、(−0.75, 0) | 82681 | 3/3、0/3 | rev60、rev75 |
| (+0.42, +0.18)、(+0.50, +0.22) | 82681 | 各 0/3 | diag46、diag55 |

`lat55/2` 的种子为 82683。机器人在 3.04 s 遭到侧推，首秒内 4 步越界，受推后 0.82 s 重新连续稳定并推进至少 0.20 m，12.26 s 完成任务。相反方向同种子保持在窗口内。初版和中间候选的表现不计入最终成绩。强侧推方向不对称、大斜向冲击和相机完全失效仍是风险。全部 121 次记录中有 103 次完成、17 次跌倒和 1 次遮挡深度导致的碰撞。各组刻意设置了不同难度，合计比例不代表实际使用中的成功率。

## Windows 本地 PowerShell

下列命令从 CHE 根目录执行。第一段复用本地 DRL_env 和现有 ONNX 依赖，指向正式权重，所有复测写入新目录。组内机器如已在环境中提供 ONNX 依赖，可省略 `onnxlib` 路径。

```powershell
Set-Location D:\robot\rework\CHE
$py = 'D:\anaconda\envs\DRL_env\python.exe'
$env:PYTHONPATH = '.;source/che_lab;source/beyondAMP;source/rsl_rl_amp;outputs/x2_nav_gtrxl/transfer/onnxlib'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$root = 'outputs/x2_nav_gtrxl/balance'
$out = "$root/recheck"
$runner = 'scripts/sim2sim/run_x2_nav.py'
$beam = @('--student', "$root/release/x2_nav.onnx", '--end_to_end', '--course', 'beam')
```

`--seed` 和 `--trials` 一起决定布局。复现一组中的某个回合，应按整组生成后查看对应的 `trial_XXX`。`--require_push` 会在未触发、未恢复推进或未完成时返回非零退出码。`--sensors_only` 仅去除 sim2real 附带的执行器、摩擦和电机增益变化，显式传入的动力学选项仍生效。每条保存 `summary.json` 和 `episode.csv`，每组生成 `episodes.csv`。

```powershell
& $py $runner @beam --dynamics grip --require_push --seed 3194 --trials 3 --output "$out/grip"
& $py $runner @beam --friction_scale 1.30 --seed 4413 --trials 3 --output "$out/hard"
& $py $runner @beam --sim2real stress --sensors_only --seed 34921 --trials 6 --output "$out/sensors"
& $py $runner @beam --sim2real field --seed 20711 --trials 3 --output "$out/field"
& $py $runner @beam --dynamics grip --require_push --seed 29311 --trials 6 --output "$out/freshg"
& $py $runner @beam --dynamics grip --sim2real field --require_push --seed 68705 --trials 10 --output "$out/fresh"
& $py $runner @beam --push_velocity 0 -0.55 --require_push --seed 82681 --trials 3 --output "$out/side"
```

最后一行是已知失败压力组，预期两次跌倒、一次恢复，返回非零。重建权重时，原始示范与专家存档取自[视觉导航初始化](X2_Nav_EndToEnd.md)。`--balance` 额外使用已归档的 Posture-v2 快照，非默认位置可用 `--teacher_ckpt` 指定。导出时使用同一权重重新录制的 `--save_trace` 轨迹核对推理误差，保留原有 release 文件。

```powershell
$src = 'outputs/x2_nav_gtrxl/vision_goal'
$expert = 'outputs/x2_nav_gtrxl/robust/2026-12-22_12-17-23/ppo_54.pt'
$frames = @("$src/calibration/turn1", "$src/calibration/turn3") + @(0..5 | ForEach-Object { "$src/calibration/beam$_" })
& $py scripts/initialize_x2_nav.py --expert $expert --episodes @frames --output "$out/init" --balance --seed 43
& $py scripts/export_x2_nav.py --student "$out/init/student.pt" --output "$out/init" --trace "$root/release/both/2/student_trace.pt"
```

## 手动同步及服务器范围

Windows 本地 PowerShell 的 `git add`、`git commit`、`git push` 和 Linux 组内 GPU 服务器 SSH 终端 Bash 的 `git pull --ff-only` 依次见[手动同步命令](X2_Nav_EndToEnd.md#由项目成员手动同步)。清单包含本轮文件及上阶段所需依赖。由项目成员核对后执行，模型与日志保留在 Git 之外。服务器后续验证可沿用同页的 tmux、yxm_fusion 与 trainreg 流程，指向独立传输的本版 `student.pt`。本次没有启动服务器训练或真机部署。
