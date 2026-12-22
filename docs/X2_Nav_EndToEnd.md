# 灵犀 X2 端到端目标导航与视觉下蹲

本页记录视觉导航初版。后续同一端到端架构的权重、强扰动测试和失败边界见 [X2 蹲行与平衡验收](X2_Nav_Balance.md)。

## 初版结论

`GoalVisualStudent` 使用同一份权重完成前方偏置目标走停、空场直行和单根矮梁下蹲通行。全部成绩来自 Windows 本地 MuJoCo 闭环。模型通过成功示范和离线数值初始化得到，本轮未运行 IsaacLab 训练或真机试验。桌下深蹲留在独立实验中。

部署侧每 20 ms 接收 103 维本体、相对目标和里程计观测，输出 29 维关节动作。头部深度流为 10 Hz，64×40 的轴向深度和有效掩码补边至 64×48。CNN 和两层 GTrXL 持续更新短期记忆。首个有效帧额外保留目标距离、目标方向和三个学到的视觉特征，供机器人低头、横梁离开视野时继续使用。没有障碍类别、梁底高度、道路布局、指定速度、姿态命令或独立动作切换器。关节限幅与 PD 执行保持原有接口。

训练时允许旧版 `RobustStudent` 生成示范。在相同视觉历史下，采样不同的横向误差、航向、倾斜和角速度，读取专家网络的隐层响应及关节修正。通过正则化最小二乘和低秩分解初始化连续的目标和视觉响应，推理端只保留学生网络。旧版策略中的几何识别、刹车规则和地标状态均不随学生导出。新策略仍可用连续轨迹蒸馏和 PPO 更新。训练专用预测头从当前图像预测 25 个控制步后的专家动作，跳过失败、重复帧和越过回合边界的标签。

## 冻结权重后的实测

本次初始化取种子 17921 的 2 条成功偏置目标和 6 条成功过梁示范的首个有效帧。所有下列正式对照使用相同 ONNX。模型 SHA-256 为 `875401fb2fa558f2abc816fa82585d0dac7fb0918e325bcf75e62fd8ec2245f4`。评测目录相对 `outputs/x2_nav_gtrxl/vision_goal/`。

| 场景 | 起始种子 | 成功 | 记录目录 |
|---|---:|---:|---|
| 原来全部超时的偏置目标 | 20290515 | 6/6 | `a/held_out` |
| 另一组偏置目标 | 20410118 | 8/8 | `a/new_turns` |
| 改变梁位置与梁底高度 | 20410117 | 6/6 | `a/beams` |
| 改变梁位置、目标距离、左右偏置与初始航向 | 21817 | 6/6 | `verified/combined` |
| 梁底高 1.151 m，目标 3.65 m | 43 | 1/1 | `verified/beam` |
| 同目标、同头部碰撞体，移除横梁 | 43 | 1/1 | `a/open` |
| 梁仍在，遮挡深度和有效掩码并保留帧时序 | 43 | 0/1，撞头 | `a/beam_mask` |
| 同样遮挡，移除横梁 | 43 | 1/1 | `a/open_mask` |
| 场地传感和执行器扰动 `field` | 20711 | 1/3，跌倒和超时各一次 | `a/beam_field` |
| 高摩擦、动力学变化和推搡 `grip` | 3194 | 0/3，跌倒一次、超时两次 | `a/beam_grip` |

种子 43 的实梁试验中，骨盆最低 0.454 m，头部保护球最小净空 0.086 m，离开梁下后骨盆回到 0.658 m。终点误差 0.110 m，用时 18.14 s。移除横梁后骨盆最低 0.635 m。对照回放 `comparison.mp4` 使用保存的仿真关节位置，左上角显示头部深度。

成功要求无碰撞、无跌倒、未超时。矮梁课程还要低姿进入并让全身清出梁后。最终必须在 0.28 m 目标半径内直立，水平速度和绝对偏航角速度的 0.2 s 均值分别不超过 0.05 m/s 和 0.10 rad/s，连续保持 3 s。梁课程上限 20 s。短时恢复平衡或完成过梁都不能单独计为成功。

方向测试分布为前方 2.4–3.8 m、横向 ±0.65 m、初始航向 ±0.14 rad。矮梁采样范围为前方 1.64–1.80 m、梁底 1.15–1.18 m。组合组目标为前方 3.40、3.55、3.75 m，左右偏置 0.20 m，初始航向 ±0.035 rad。结论仅覆盖所测样本。首帧视觉特征很重要，尚未验证后方目标、途中换目标、起步时不可见的梁、连续障碍或任意净空的桌子。仿真里程计和骨盆高度仍依赖仿真位姿。传感扰动下旧专家通过 3/3，高摩擦组也仅为 0/3。后续需分别改善感知扰动适应和受推后的蹲行推进。

## Windows 本地 PowerShell

以下命令从 CHE 根目录执行。复用已有解释器和 ONNX 工具目录，生成物都留在忽略的 `outputs/`。正式导出的 `x2_nav.onnx` 与同目录 `x2_nav.json` 必须配套，评测时 `--end_to_end` 会拒绝旧控制器。

```powershell
Set-Location D:\robot\rework\CHE
$py = 'D:\anaconda\envs\DRL_env\python.exe'
$env:PYTHONPATH = '.;source/che_lab;source/beyondAMP;source/rsl_rl_amp;outputs/x2_nav_gtrxl/transfer/onnxlib'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$root = 'outputs/x2_nav_gtrxl/vision_goal'
$model = "$root/verified/x2_nav.onnx"
$runner = 'scripts/sim2sim/run_x2_nav.py'
$out = "$root/recheck"
& $py -m pytest -q tests/test_x2_end_to_end.py tests/test_x2_nav.py tests/test_x2_beam.py tests/test_x2_door.py tests/test_x2_course.py tests/test_x2_corridor.py tests/test_x2_transfer.py tests/test_x2_table.py tests/test_x2_generalized_nav.py
```

### 复测现有权重

`--trials` 与 `--seed` 共同决定布局。每条路线保存 `summary.json`、`episode.csv` 和 `depth.npz`，整组汇总为 `episodes.csv`。`--save_trace` 额外保留策略输入和延迟前的动作。任意一条失败会返回非零退出码，负对照和压力组需要查看具体失败类型。

```powershell
$common = @('--student', $model, '--end_to_end')
& $py $runner @common --course turn --seed 20290515 --trials 6 --output "$out/original"
& $py $runner @common --course turn --seed 20410118 --trials 8 --output "$out/new"
& $py $runner @common --course beam --seed 20410117 --trials 6 --output "$out/beams"
& $py $runner @common --course beam --offset_beam --seed 21817 --trials 6 --output "$out/combined"
& $py $runner @common --course beam --seed 43 --save_trace --output "$out/beam"
& $py $runner @common --course beam --seed 43 --open_lane --output "$out/open"
& $py $runner @common --course beam --seed 43 --mask_depth --output "$out/masked"
& $py $runner @common --course beam --seed 43 --mask_depth --open_lane --output "$out/masked_open"
& $py $runner @common --course beam --seed 20711 --sim2real field --trials 3 --output "$out/field"
& $py $runner @common --course beam --seed 3194 --dynamics grip --trials 3 --output "$out/grip"
```

### 从本地存档复现数值初始化

使用混合课程的 `ppo_54.pt` 与成功的 MuJoCo 示范目录。每个目录须包含 `summary.json` 和 `student_trace.pt`。所列顺序对应本轮初始化。`--expert` 仅用于离线生成监督信号。`--trace` 需要同一学生的闭环轨迹，本轮使用原始过梁的 907 步再加 232 步合成测试，PyTorch 与 ONNX 的最大动作绝对差为 5.27×10⁻⁶ 以内。若换了示范或模型，应先用新权重单独采集轨迹。

```powershell
$expert = 'outputs/x2_nav_gtrxl/robust/2026-12-22_12-17-23/ppo_54.pt'
$frames = @("$root/calibration/turn1", "$root/calibration/turn3") + @(0..5 | ForEach-Object { "$root/calibration/beam$_" })
& $py scripts/initialize_x2_nav.py --expert $expert --episodes @frames --output "$out/init" --seed 43
& $py scripts/export_x2_nav.py --student "$out/init/student.pt" --trace "$root/a/beam/student_trace.pt" --output "$out/init"
```

在其他机器重采示范时，先用 `scripts/export_x2_nav.py` 导出原始专家，再用该专家 ONNX 分别跑 `--course turn --trials 8` 和 `--course beam --trials 6`，两次都带 `--seed 17921 --save_trace`，此时省略 `--end_to_end`。取转向组 `trial_001`、`trial_003` 及过梁组全部六个成功目录替换上面的路径。不同仿真器版本或输入样本可能产生不同结果。

### 由项目成员手动同步

下列范围包含本轮代码和当前工作区依赖的前一阶段动力学、桌子模块。先核对暂存区，避免混入其他本地修改。权重、视频、日志和资产通过独立文件通道传输。

```powershell
git status -sb
git add -- README.md docs/X2_Nav_Impulses.md tests/test_x2_impulses.py docs/X2_Nav_Balance.md tests/test_x2_transfer.py docs/X2_Nav_EndToEnd.md docs/X2_Nav_Table.md scripts/train_amp.py scripts/export_x2_nav.py scripts/initialize_x2_nav.py scripts/sim2sim/run_x2_nav.py
git add -- source/che_lab/che_lab/core/nav_teacher.py source/che_lab/che_lab/core/x2_beam.py source/che_lab/che_lab/core/x2_corridor.py source/che_lab/che_lab/core/x2_nav.py source/che_lab/che_lab/core/x2_table.py source/che_lab/che_lab/core/x2_transfer.py source/che_lab/che_lab/tasks/x2_nav_env.py
git add -- source/rsl_rl_amp/rsl_rl_amp/algorithms/nav_calibration.py source/rsl_rl_amp/rsl_rl_amp/algorithms/nav_learning.py source/rsl_rl_amp/rsl_rl_amp/modules/nav_gtrxl.py source/rsl_rl_amp/rsl_rl_amp/runners/nav_runner.py tests/test_x2_end_to_end.py tests/test_x2_nav.py tests/test_x2_table.py
git diff --cached --stat
git commit -m "Add end-to-end X2 visual crouch and staged impact recovery for PPO"
git push origin main
```

## Linux 组内 GPU 服务器 SSH 终端（Bash）

以下为待验证的小规模 IsaacLab 方案。由成员完成推送后，在服务器检查分支、仅快进拉取、进入 tmux。

```bash
cd "$HOME/YXM/CHE" || exit 1
git status -sb
git pull --ff-only origin main
tmux new -s x2-goal-vision
```

在 tmux 内复用原有环境。先传入本地 `verified/student.pt` 在服务器上的路径，确认目标检测、相机、动作映射与物理接触。使用空闲 GPU，确保仿真与网络在同一设备。输出位于 `outputs/logs/che_x2_nav_e2e/<时间戳>/`。

```bash
cd "$HOME/YXM/CHE" || exit 1
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate yxm_fusion
nvidia-smi
read -r -p '空闲 GPU 编号 ' gpu
read -r -p '端到端 student.pt 文件路径 ' student
export PYTHONPATH="$PWD/scripts:${PYTHONPATH:-}"
export LD_PRELOAD="$CONDA_PREFIX/lib/libstdc++.so.6"
export LD_LIBRARY_PATH="$HOME/miniconda3/pkgs/libglu-9.0.3-h5888daf_1/lib:${LD_LIBRARY_PATH:-}"
common=(--task CHE-X2-Nav-GTrXL-v0 --end_to_end --device "cuda:$gpu" --rldevice "cuda:$gpu" --enable_cameras --headless)
trainreg run -- python scripts/train_amp.py "${common[@]}" --nav_stage eval --resume_ckpt "$student" --nav_course beam --offset_beam --num_envs 6 --seed 21817
```

确认 `student_episodes.csv` 中的实际通行、碰撞和停稳表现后，再进行配对蒸馏或 PPO 小批量检查。蒸馏用旧专家给出成功轨迹，奇数环境移走横梁，保留相同目标和相机。首次从零开始过梁蒸馏时可省略 `--resume_ckpt`，此时会使用成功示范的首帧做初始化。续训建议用同一学生起点作对照。每次启动复用当次采集批次，跨批次更换种子。根据 `selection.csv` 和 `selected.json` 检查闭环选模结果，零成功的候选不能通过验收。

```bash
read -r -p '混合课程专家 ppo_54.pt 文件路径 ' expert
trainreg run -- python scripts/train_amp.py "${common[@]}" --nav_stage distill --nav_expert "$expert" --resume_ckpt "$student" --nav_course beam --offset_beam --num_envs 12 --seed 4251 --max_iterations 2
```

PPO 小批量检查需要已归档的 Posture-v2 2500 快照和 38 段 V4 动作库。此处仅加载 AMP 判别器和归一化信息，策略独立采样。先单独排查传感延迟，再引入高摩擦与推搡。两轮只检查采样、反传和保存，不足以判断收敛。下载新权重后用相同 Windows 场景重新验证。

```bash
read -r -p 'Posture-v2 model_2500.pt 文件路径 ' amp
trainreg run -- python scripts/train_amp.py "${common[@]}" --nav_stage ppo --resume_ckpt "$student" --teacher_ckpt "$amp" --nav_course beam --sim2real field --num_envs 12 --seed 4252 --max_iterations 2
trainreg run -- python scripts/train_amp.py "${common[@]}" --nav_stage ppo --resume_ckpt "$student" --teacher_ckpt "$amp" --nav_course beam --dynamics grip --num_envs 12 --seed 4253 --max_iterations 2
```
