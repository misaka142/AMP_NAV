# 灵犀 X2 Ultra 复合走廊

本阶段沿用 [窄门策略](X2_Nav_Door.md)，在一个物理场景、一个回合内依次下蹲过梁、起身、侧身穿门、回正、绕过立柱、到达终点并连续站稳 3 秒。全程使用同一个 CorridorStudent、同一份记忆和一个最终目标。操作者无需给出中间目标或切换姿态。

## 验收范围

- 每行布局依次记录目标 x、目标 y、起始偏航、立柱 x、立柱 y、横梁 x、梁底高度和门心 x。横梁中心 1.64 至 1.80 m，净高 1.15 至 1.18 m。门心在横梁后方 3.95 至 4.35 m，净宽 44 cm，厚 48 cm。立柱在门心之后 4.35 至 4.85 m，横向偏置绝对值 8 至 15 cm，左右交替。终点在立柱前方 2.40 至 2.65 m，沿路线全长约 12.34 至 13.65 m。走廊沿 x 轴，起始朝向与目标方向相同。
- 训练与复测按种子和批量宽度生成固定布局，评测每个环境只计首回合。50 个随机场景在相同的障碍顺序下改变尺寸与间距，左右两侧各 25 根立柱。未验证任意顺序、横向偏置门、重复障碍或实机。仿真使用已知相机标定与相对位姿。
- 仿真器负责构建四个实体碰撞物和头部保护球。策略接收 103 维本体、目标与里程计观测，另有 64 × 40 头部轴向深度及有效掩码。深度补边到 64 × 48，10 Hz 采样，延迟 20 ms，3% 丢帧和 1.5% 空洞。控制频率 50 Hz。障碍坐标、布局索引和通行判定均不作为控制输入。
- [视觉记忆](../source/rsl_rl_amp/rsl_rl_amp/modules/nav_gtrxl.py)从宽横带、双门框及窄竖带提取类别和深度，用相对目标位置跟踪距离。越过估计梁心 0.95 m、门心 2.05 m、立柱中心 0.75 m 后，可用新深度帧更新障碍。中间不重置 32 帧历史。根据初始目标方向、当前偏航和横向位移判断柱子在哪一侧。姿态插值、收臂和转向保留显式规则，PPO + AMP 在迁移的动作网络上微调。
- [通行判定](../source/che_lab/che_lab/core/x2_corridor.py)只依赖实际几何与姿态。六个节点依次为低姿过梁、全身出梁后起身、侧身进入门中心、全身出门、恢复前进朝向、全身越过立柱。出障碍要求全部连杆原点超过后沿 0.20 m，另检实体接触。侧身进入后至出门前，偏航角正弦绝对值须大于 0.94。回正时朝向偏差须小于 30°。记录的节点均为从 0 开始的控制步。
- 48 s 内达到终点半径 0.28 m，骨盆高度至少 0.58 m、重力投影 z 小于 −0.95，最近 0.2 s 内水平速度模长均值不超过 0.05 m/s，绝对偏航角速度均值不超过 0.10 rad/s，连续保持 150 步才计成功。提前转身、碰撞、跌倒或超时均失败。Isaac Sim 检查每步内 4 个物理子步的接触，MuJoCo 每 2 ms 检查碰撞对。MuJoCo 表面最小距离按 50 Hz 采样，不能作为连续时间的安全裕量。

## 本次实验

训练从窄门第 28 轮检查点启动。提交 `1fb89c5` 在 32 个环境中训练 40 轮，每轮 50 个控制步，共 64,000 步，种子 42。训练探索中结束的 32 个回合全部完成。独立评测时关闭动作探索，保留深度丢帧和空洞。

首轮开发过程中，直接用图像中心判断绕柱方向只完成 4/6，另两次为左腕碰柱。加入位姿补偿后原布局达到 6/6。随后在种子 748 的 20 个复合布局上，迁移初值已在两个仿真器各通过 20/20。单独窄门回归暴露了起步偏航问题，提交 `6129f9a` 保留首帧目标方向后，初值单门回归从 2/20 提升到 20/20，复合开发组仍为 20/20。最终导出和独立验收均采用修正后的推理代码和第 40 轮权重。不能将通行率归功于强化学习单项。

| 评测条件 | 种子 | Isaac Sim | MuJoCo ONNX |
| --- | --- | ---: | ---: |
| 复合走廊验收 | 20270201 | 19/20 | 20/20 |
| 随机留出布局 | 20270301 | 49/50 | 50/50 |
| 关闭深度的对照 | 20270201 | 0/20 | 0/20 |

两组均达到项目建议门槛 18/20 与 40/50。两端逐行比对全部布局参数，成功回合均按顺序通过六个节点并连续停稳 3 s。验收组成功回合平均误差为 12.80 与 9.62 cm，平均耗时 31.94 与 36.77 s。随机组分别为 13.01 与 9.63 cm、31.86 与 36.71 s。正常视觉的 70 条路线中，MuJoCo 最小采样表面间距为 4.11 mm。

Isaac Sim 验收组的环境 18 和随机组的环境 14 都在回正后向右绕柱时碰撞，没有跌倒、提前转身或超时。两次终止时，骨盆距柱心纵向约 0.57 m，横向分别位于路线右侧 0.21 与 0.23 m。碰撞传感器记录了门板、梁体或立柱的接触，未给出人体具体接触部位。另在训练布局上关闭探索时完成 31/32，环境 20 同样在绕柱时碰撞。保留首次评测数据，录像复跑不重复计分。

关闭深度后各有 20 次碰撞，均未完成过梁。MuJoCo 的接触连杆均为头部。此对照仅用于诊断，当前策略未实现深度失效停车。另以同一份 ONNX 分别复测空场、矮梁、立柱和窄门，结果为 每组 20/20。前三组种子 20261225，窄门种子 20270101。

导出检查包含 1,600 个实际控制步与 232 个合成步。ONNX 对 CPU PyTorch 的归一化动作最大绝对误差为 1.061 × 10⁻⁵，门与障碍记忆最大差 2.39 × 10⁻⁷ 以内。直接比较 CPU 与 TF32 记录最大差 0.0121，按原批量 20 复核，CUDA TF32 与原记录最大差 0.000294 以内，CUDA FP32 与 CPU 之间为 0.0000212 以内。

## Linux 服务器 SSH 终端（Bash）

进入 CHE 项目根目录的 tmux 会话并使用原有 yxm_fusion 环境。检查 Git 版本和显卡占用，选空闲显卡。沿用窄门阶段的机器人资产、V4 动作库与 Posture-v2 教师。需登记的服务器保留 trainreg 前缀。

```bash
cd "$HOME/YXM/CHE" || exit 1
conda activate yxm_fusion
git status -sb
nvidia-smi
read -r -p '可用 GPU 编号 ' gpu
prefix=(trainreg run --)
common=(--task CHE-X2-Nav-GTrXL-v0 --nav_course corridor --device "cuda:$gpu" --rldevice "cuda:$gpu" --headless --enable_cameras --nav_video --kit_args="--/renderer/multiGpu/enabled=false --/plugins/carb.tasking.plugin/threadCount=6")
```

仅在已获免登记授权的机器上清空登记前缀。

```bash
prefix=()
```

用上阶段的窄门 PPO 检查点迁移到复合任务。按终端的 nav 路径查找 `corridor_initial.pt`、`training.csv`、`ppo_40.pt` 和训练布局的确定性评测结果。若用最新版源码从头训练，首轮起就会采用修正后的目标方向。复验已有结果可以跳过训练。

```bash
read -r -p '窄门 ppo_28.pt 路径 ' parent
"${prefix[@]}" python -u scripts/train_amp.py "${common[@]}" --nav_stage ppo --resume_ckpt "$parent" --num_envs 32 --max_iterations 40 --seed 42
```

将下列 student 指向复合走廊第 40 轮检查点。每条命令独立运行。第一组为 20 条验收路线，第二组为 50 条留出路线，第三组遮挡深度。批量和种子必须配套使用。每个目录的 `student_episodes.csv` 记录所有首回合，逐步状态、视频和导出验证轨迹仅记录环境 0。

```bash
read -r -p '走廊 ppo_40.pt 路径 ' student
evaluate=(--nav_stage eval --resume_ckpt "$student" --max_iterations 1)
"${prefix[@]}" python -u scripts/train_amp.py "${common[@]}" "${evaluate[@]}" --num_envs 20 --seed 20270201
"${prefix[@]}" python -u scripts/train_amp.py "${common[@]}" "${evaluate[@]}" --num_envs 50 --seed 20270301
"${prefix[@]}" python -u scripts/train_amp.py "${common[@]}" "${evaluate[@]}" --num_envs 20 --seed 20270201 --nav_blind
```

提交 `ad22dae` 支持按环境编号复录。分别保持原种子与环境数，`--nav_video_env` 只改变要保存的视角、逐步 CSV 和轨迹。新目录中仍有该批所有环境的首回合指标。复跑结果可能因 GPU 物理计算的差异而变化。

```bash
"${prefix[@]}" python -u scripts/train_amp.py "${common[@]}" "${evaluate[@]}" --num_envs 20 --seed 20270201 --nav_video_env 18
"${prefix[@]}" python -u scripts/train_amp.py "${common[@]}" "${evaluate[@]}" --num_envs 50 --seed 20270301 --nav_video_env 14
```

指定第一组原始环境 0 的目录，按原批量 20 回放 CUDA TF32 和 FP32 动作，得到 `cuda_replay.pt`。将检查点、轨迹和回放文件一并下载到本地。

```bash
read -r -p '20 条正常视觉验收目录 ' eval_dir
"${prefix[@]}" python scripts/export_x2_nav.py --student "$student" --trace "$eval_dir/student_trace.pt" --cuda_replay "cuda:$gpu" --batch 20 --output "$eval_dir"
```

## Windows 本地 PowerShell

在 CHE 根目录使用已配好 MuJoCo、onnx 和 onnxruntime 的 DRL_env 运行回归测试并导出模型。导出成功时，`x2_nav.json` 包含关节顺序、记忆结构、标定和误差。与 `x2_nav.onnx` 放在同一目录。

```powershell
$python = 'D:\anaconda\envs\DRL_env\python.exe'
& $python -m pytest -q tests/test_x2_corridor.py tests/test_x2_door.py tests/test_x2_beam.py tests/test_x2_course.py tests/test_x2_nav.py
$student = Read-Host '本地 ppo_40.pt 路径'
$trace = Read-Host '本地 20 条验收轨迹及 CUDA 回放目录'
$out = 'outputs/x2_nav_gtrxl/corridor_recheck'
& $python scripts/export_x2_nav.py --student $student --trace "$trace/student_trace.pt" --reference "$trace/cuda_replay.pt" --output "$out/export"
```

下面使用同一 ONNX 以 500 Hz 物理步长和深度噪声闭环复测。每组输出 `episodes.csv` 与逐回合原始深度、姿态和控制记录。脚本在出现任意失败回合时返回 1，遮挡组预期失败。

```powershell
$model = "$out/export/x2_nav.onnx"
& $python scripts/sim2sim/run_x2_nav.py --student $model --noise --course corridor --trials 20 --seed 20270201 --output "$out/standard"
& $python scripts/sim2sim/run_x2_nav.py --student $model --noise --course corridor --trials 50 --seed 20270301 --output "$out/holdout"
& $python scripts/sim2sim/run_x2_nav.py --student $model --noise --course corridor --trials 20 --seed 20270201 --blind --output "$out/blind"
```
