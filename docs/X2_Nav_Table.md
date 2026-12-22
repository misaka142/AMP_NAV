# 灵犀 X2 Ultra 蹲行恢复与桌下通行

本次沿用混合课程的 `ppo_54.pt`，调整深度判别、蹲行和反馈控制，重新导出 ONNX。未做新一轮 PPO。下文的闭环结果来自 Windows、DRL_env、MuJoCo 4.0.1、CPU ONNX Runtime 和 500 Hz 物理仿真。IsaacLab 训练端只做了源码检查，本次未上服务器或真机。

## 桌下能走多低

测量地面到桌底最低障碍的垂直距离。量腿间净宽时取内侧最窄处。沿行进方向量桌板前沿到后沿的距离。抽屉、横撑、斜腿、椅子和地面高差可能改变这三个值。本场景仅有水平桌板和四条竖直方腿，正对桌子中心出发，桌高在回合内固定。

| 桌底净高 | 腿间净宽 | 通行长度 | 头部保护球最小余量 | 结果 |
|---:|---:|---:|---:|---|
| 1.12 m | 0.90 m | 0.60 m | 5.22 cm | 成功 |
| 1.17 m | 1.10 m | 0.90 m | 10.16 cm | 成功 |
| 1.22 m | 1.24 m | 1.20 m | 15.07 cm | 成功 |

上表每组只跑一次，开启原相机噪声，未叠加额外动力学随机化。桌板厚 6 cm、总宽 1.44 m，腿边长 8 cm，前沿距起点 1.45–1.60 m。命令行允许的尺寸范围分别为表中各列的最小值至最大值。这个范围用于生成测试场景，范围内也会失败。输入超出范围时脚本拒绝启动。此检查依赖已知尺寸，不能作为相机在线判定任意桌子可通行的依据。

策略从深度图检查薄桌沿、两侧支撑和中央开口，估算近端距离。它没有读取布局真值，也没有实时估计精确净高或远端长度。桌沿消失后按里程计保持低姿，按最长 1.20 m 留出起身空间。低姿采用同一个目标。对不同的桌子，实际效果仍受步态漂移、腿间宽度和接触条件影响。独立 `table` 课程没有引入途中升降的桌子或混合路线里的连续桌子。

**降低桌面的对照。** 把种子 9506 的同一条轨迹按 10 Hz 取出 199 帧，保持所有关节位置不动，只改变桌板高度并重新计算几何接触。该段头部保护球的最高点约 1.066 m。原净高 1.174 m 没有接触桌板。净高 1.05 m 时有 42 帧头部接触，净高 0.75 m 时有 58 帧肩部或躯干接触。该对照检验现有姿态的几何可行性，未运行更低姿态的闭环策略。对净高约 0.75 m 的桌子，应规划绕行。若必须穿越，需要另行开发和验证更低姿态、接触方式与起身动作。

## 控制与判分

- `RobustStudent` 使用投影重力前向分量和俯仰角速度，按 50 ms 预测过度前倾，给双髋增加最大 0.12 rad 的俯仰修正。只在矮梁和桌下场景生效。低姿阶段将原有速度与高度偏移乘 1.07，满幅等效目标约 0.458 m 和 0.329 m/s。桌前加一段针对该步态右漂的横向补偿。旧 ONNX 保留旧图，须使用重新导出的文件。
- 视野丢失时，已进入低姿过渡的机器人按记忆和里程维持原过渡，避免突然站起。这不保证断流时的安全性。
- 桌下按顺序检查头部在前后两排桌腿之间低姿穿过、所有连杆原点越过后沿 20 cm。下方要求骨盆不高于 0.52 m、半径 10.5 cm 的头部保护球留有余量。偏离开口或提前起身记为 `left_passage`。任一物理子步碰到桌板或腿即失败。55 秒内须恢复直立，在目标 28 cm 内按原速度窗口停稳 3 秒。混合路线沿用原有 68 秒限时和检查点。
- `--sim2real` 控制已有传感器、伺服及 MuJoCo 力矩扰动。新增 `--dynamics wide` 取滑动摩擦倍率 0.75–1.30，`grip` 取 1.08–1.30。两档都把整机连杆质量和惯量按同一倍率缩放 0.95–1.05，主动关节 PD 刚度和阻尼分别缩放 0.95–1.05 和 0.90–1.10。各环境按种子固定采样，单独随机数流。动力学档位接管原摩擦抽样，显式 `--friction_scale` 优先级最高。默认 `off` 保留原实验条件。
- 每回合给根部一次水平速度增量，方向随机，幅度 0.06–0.18 m/s。蹲行课程在骨盆连续不高于 0.51 m 达 12–40 步后触发。其他课程在 112–140 步后触发。MuJoCo 可用 `--push_velocity VX VY` 覆盖，单位 m/s，采用世界坐标系。设为两个零关闭。未开新动力学时，手动扰动对应 25 或 125 步。该扰动模拟速度突变，未标定成实际推力。
- `push_tick` 为空表示未触发。`recovery_s` 记录扰动后首次满足连续 15 步姿态窗口的结束时间，最小值为 0.30 秒。要求投影重力前向与横向分量绝对值分别小于 0.34 和 0.15，横滚与俯仰角速度合成值低于 1.5 rad/s，期间未跌倒或碰撞。它允许从未离开窗口的情况。之后仍可能失败，最终以 `status` 判定。

## 本地结果

所有混合路线沿用 [前一版评测](X2_Nav_Robust.md) 的权重、噪声和分数口径。前两行旧成绩取自本地历史记录。推搡对照把旧、新 ONNX 在当前仿真器上按同一组布局和种子复跑，固定摩擦倍率，按各自进入低姿的时刻触发推搡。其他组没有旧模型对照。

| 场景和扰动 | 种子 | 旧版成功 | 本次成功 | 本次失败 |
|---|---:|---:|---:|---|
| 混合，field | 20280201 | 19/20 | 20/20 | 无 |
| 混合，stress | 20280201 | 13/20 | 18/20 | 跌倒 2 |
| 混合，field，摩擦 1.12，向前增加 0.15 m/s | 20290601 | 0/6 | 4/6 | 跌倒 2 |
| 混合，field + wide | 20290530 | 未测 | 5/8 | 跌倒 3 |
| 桌子，field | 20290501 | 未测 | 7/8 | 碰腿 1 |
| 桌子，field + wide | 20290615 | 未测 | 6/8 | 碰腿 2 |
| 桌子，field + grip | 20290515 | 未测 | 4/8 | 碰腿 2，偏离通道 2 |

混合 field 的 20280301 组仅重跑原先失败的编号 0、8、19、32、43、49，均成功，未重跑原组剩余 44 条。高摩擦定向推搡组中，旧版 3/6 达到短时姿态窗口，新版 6/6 达到，其中 2 条后来跌倒。所有场景用于开发或复测，样本量小，不能推断实际部署成功率。主要待解决问题是横向漂移导致右腕碰腿、高摩擦叠加扰动时失衡，以及较慢的低姿推进。

本地忽略目录 `outputs/x2_nav_gtrxl/recovery/` 中 `scores.csv` 和 `episodes.csv` 汇总 98 次运行，包括 6 条旧模型对照和 8 条种子从 9500 开始的开发样例。`verified/x2_nav.onnx` 与同名 JSON 需一起使用。其二进制与评测用 `v4/x2_nav.onnx` 相同。校验用 993 步桌下闭环输入和 232 步合成输入，PyTorch CPU 与 ONNX 最大动作绝对误差 6.62 × 10⁻⁶ 以内。`X2_table.mp4` 用实际记录的 10 Hz 关节姿态渲染，种子 9506，含向前 0.15 m/s 的速度扰动。

## Windows 本地 PowerShell

在 CHE 根目录使用已有 DRL_env 与本机 ONNX 依赖。第一组命令运行导航测试，再从混合模型导出到独立目录，避免覆盖已有验证包。成功时会打印测试结果和导出精度报告。没有提供轨迹时只做 232 步合成校验。

```powershell
Set-Location D:\robot\rework\CHE
$py = 'D:\anaconda\envs\DRL_env\python.exe'
$env:PYTHONPATH = 'source/che_lab;source/beyondAMP;source/rsl_rl_amp;outputs/x2_nav_gtrxl/transfer/onnxlib'
& $py -m pytest -q tests/test_x2_table.py tests/test_x2_transfer.py tests/test_x2_nav.py tests/test_x2_beam.py tests/test_x2_door.py tests/test_x2_course.py tests/test_x2_corridor.py
$student = 'outputs/x2_nav_gtrxl/robust/2026-12-22_12-17-23/ppo_54.pt'
$out = 'outputs/x2_nav_gtrxl/table_recheck'
& $py scripts/export_x2_nav.py --student $student --output "$out/export"
```

下面分别检查指定尺寸的桌子、随机桌子、高摩擦推搡，以及相同路线的常规和强扰动。三个尺寸参数均为米，`--table_bottom` 是净高，`--table_width` 是腿间净宽，`--table_length` 是前进方向的长度。省略某个尺寸时会随机生成。每组保留 `--seed` 和 `--trials` 的组合以复现布局。每条路线输出 `summary.json`、`episode.csv` 和 `depth.npz`。有失败回合时脚本返回 1，尺寸不在允许范围时返回 2。

```powershell
$model = "$out/export/x2_nav.onnx"
$run = 'scripts/sim2sim/run_x2_nav.py'
& $py $run --student $model --course table --table_bottom 1.12 --table_width 0.90 --table_length 0.60 --noise --seed 9500 --output "$out/small"
& $py $run --student $model --course table --sim2real field --seed 20290501 --trials 8 --output "$out/tables"
& $py $run --student $model --course table --sim2real field --dynamics wide --seed 20290615 --trials 8 --output "$out/tables_wide"
& $py $run --student $model --course table --sim2real field --dynamics grip --seed 20290515 --trials 8 --output "$out/tables_grip"
& $py $run --student $model --course mixed --sim2real field --friction_scale 1.12 --push_velocity 0.15 0 --seed 20290601 --trials 6 --output "$out/push"
& $py $run --student $model --course mixed --sim2real field --dynamics wide --seed 20290530 --trials 8 --output "$out/mixed_wide"
& $py $run --student $model --course mixed --sim2real field --seed 20280201 --trials 20 --output "$out/field"
& $py $run --student $model --course mixed --sim2real stress --seed 20280201 --trials 20 --output "$out/stress"
```

### 由项目成员手动同步

在 Windows 本地 PowerShell 查看状态并只暂存本次源文件、测试和文档。核对暂存区后提交并推送到 main。保留先前未提交的动作库工作，避免一并提交。

```powershell
git status -sb
git add -- docs/X2_Nav_Table.md scripts/train_amp.py scripts/sim2sim/run_x2_nav.py source/che_lab/che_lab/core/x2_beam.py source/che_lab/che_lab/core/x2_nav.py source/che_lab/che_lab/core/x2_table.py source/che_lab/che_lab/core/x2_transfer.py source/che_lab/che_lab/tasks/x2_nav_env.py source/rsl_rl_amp/rsl_rl_amp/modules/nav_gtrxl.py source/rsl_rl_amp/rsl_rl_amp/runners/nav_runner.py tests/test_x2_table.py
git diff --cached --stat
git commit -m "Stabilize X2 crouch and evaluate table traversal with seeded dynamics"
git push origin main
```

## Linux 服务器 SSH 终端（Bash）

确认本地已推送后，由成员在服务器项目目录检查分支，使用仅快进拉取，遇到分叉会停止。进入 tmux 保持前台登记进程，使用原有 yxm_fusion、机器人资产和动作库。

```bash
cd "$HOME/YXM/CHE" || exit 1
git status -sb
git pull --ff-only origin main
tmux new -s x2-table
```

在该 tmux 内先做小批量评估，确认碰撞体、相机、推搡和控制正常。把已有混合课程 PPO 检查点路径和经确认可用的显卡编号填入交互提示。下方环境路径沿用本项目原服务器配置，目标是生成评测目录与 `student_episodes.csv`。此处的 IsaacLab 路径本次未运行。

```bash
cd "$HOME/YXM/CHE" || exit 1
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate yxm_fusion
nvidia-smi
read -r -p '可用 GPU 编号 ' gpu
read -r -p '混合课程 ppo_54.pt 的路径 ' student
export PYTHONPATH="$PWD/scripts:${PYTHONPATH:-}"
export LD_PRELOAD="$CONDA_PREFIX/lib/libstdc++.so.6"
export LD_LIBRARY_PATH="$HOME/miniconda3/pkgs/libglu-9.0.3-h5888daf_1/lib:${LD_LIBRARY_PATH:-}"
common=(--task CHE-X2-Nav-GTrXL-v0 --headless --enable_cameras --device "cuda:$gpu" --rldevice "cuda:$gpu" --resume_ckpt "$student" --sim2real field --nav_course table --seed 20290515)
trainreg run -- python scripts/train_amp.py "${common[@]}" --nav_stage eval --dynamics grip --num_envs 8 --max_iterations 1
```

确认小批量评估正常后，可在同一 tmux 内试跑 2 轮 PPO，检查恢复训练、判别器和检查点写出。`wide` 同时开启质量、惯量、刚度、阻尼、摩擦、速度扰动及失衡惩罚。这里的 2 轮用于检查流程，不能据此判断收敛。下载新权重后需重新验证桌子和原混合路线，避免单一场景微调损伤过门和绕柱能力。

```bash
trainreg run -- python scripts/train_amp.py "${common[@]}" --nav_stage ppo --dynamics wide --num_envs 8 --max_iterations 2
```

训练端按 [IsaacLab v2.3.0 关节与根速度接口](https://isaac-sim.github.io/IsaacLab/v2.3.0/source/api/lab/isaaclab.assets.html) 和 [同版本事件实现](https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/source/isaaclab/isaaclab/envs/mdp/events.py) 接入物理扰动。PhysX 端用重叠的固定尺寸板和分段桌腿匹配随机外形，腿底离地 5 mm，避免地面触发碰撞传感器。MuJoCo 端是整块桌板和四根落地桌腿。两端的摩擦混合、伺服和接触求解各异，需分别测量。
