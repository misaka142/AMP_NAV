# X2 直立导航复验

本阶段沿用 CHE-X2-Nav-GTrXL-v0。先完成 [3 米蒸馏和走停训练](X2_Nav_GTrXL_run.md)。下列相对路径均以 CHE 仓库根目录为起点。训练与复验必须使用相同的模型结构和 29 关节顺序。不要用这些检查点直接驱动真机。

## 策略与场景

- 从提交 `08d8ae1` 起，CourseStudent 和 BeamStudent 在前向余距从 0.90 m 缩短到 0.30 m 时，逐渐从跟踪目标方向切换为纠正相对起步航向的偏差。回正项为 `−0.35 × sin(当前航向 − 起步航向)`。起步航向只用于制动时抑制残余旋转，验收不要求固定终点朝向。这一改动适用于目前朝前设置目标的单障碍路线。
- 用新代码加载原有的 PyTorch 检查点即可复验。旧 ONNX 保留导出时的转向逻辑，须重新导出，并使用新代码生成的同一批次轨迹和 CUDA 回放检查误差。模型参数、传感器输入和停车判据保持不变。
- 原 WalkStopStudent 权重保留原有响应。选 turn 或 pillar 进入 PPO 时，从 WalkStopStudent 的步态与制动曲线初始化 CourseStudent，并从冻结的 Posture-v2 投影中提取侧移和转向权重。此时重新初始化优化器和探索噪声。从 CourseStudent 继续同阶段训练才恢复优化器。评测按文件内的模型参数识别类型，加载后不需要教师。
- CourseStudent 在一个前向图里结合几何转向、CNN、GTrXL、步态映射和踝关节反馈。采用 X2 自身的重力投影与角速度，在纵向余距低于 0.28 m 后逐步增加制动反馈，单侧踝俯仰目标最多增加 0.12 rad。动作仍走原有的限幅和缩放。MuJoCo 保留原厂关节干摩擦和接触参数。
- straight 为正前方 3 m。turn 的目标纵向 2.4 至 3.8 m，横向 ±0.65 m，初始偏航 ±0.14 rad。pillar 的方柱边长 0.3 m、高 1.6 m，中心前方 1.65 至 1.85 m，左右各偏 0.08 至 0.15 m，目标在前方 4.2 m。每次启动按种子生成固定布局，每个训练环境复位后仍沿用原布局。复验应使用独立种子。
- 单柱规则使用前四个新鲜深度帧中首个满足条件的观测。在原始深度的顶部 6 行、中间 32 列中，至少 15 个有效像素落在 0.75 至 2.05 m 内才锁定。根据横向质心选择空余侧，以近似投影估计柱心距离，结合相对目标与里程计在出柱后逐步收回侧向偏移。两侧参考偏移量按该步态的非对称响应分别设置，向左 0.90 m，向右 1.32 m。偏移量为策略内部特征，实际轨迹还取决于速度与动力学。
- 该规则假设起步时看得见一根立柱，取值范围依赖名义相机参数。无法凭该场景断定网络学会了任意避障。关闭深度会同时影响几何和神经网络分支。真机环境还需要相机标定、可靠定位和感知失效保护。低梁、窄门及多障碍路线尚未纳入此阶段。
- Isaac Sim 使用同一个运动学刚体渲染并检测碰撞。每个控制步检查最近 4 个物理子步的柱体接触力。MuJoCo 同一方柱参与射线和接触求解，每个物理步检查接触对。撞柱、跌倒、超时均优先于成功。停稳判据沿用 0.28 m、0.05 m/s、0.10 rad/s、0.2 s 均值窗口和连续 3 s 直立。min_link_origin_gap_m 是各连杆原点到柱体水平轮廓的近似距离，MuJoCo 另以 50 Hz 采样碰撞体表面间距 min_surface_gap_50hz_m。

## Linux 服务器 SSH 终端（Bash）

进入项目和已有环境，检查 GPU 用量及数据。以下命令假设已在 tmux 中，设备号按实际资源填写。登记服务器保留 trainreg 前缀。仅在服务器明确免登记时将前缀设为空数组。在交互终端认证，不在命令或文件中放入密钥。

```bash
cd "$HOME/YXM/CHE" || exit 1
conda activate yxm_fusion
nvidia-smi
(cd data/motions/x2_ultra_v4 && sha256sum --quiet -c SHA256SUMS)
read -r -p '可用 GPU 编号 ' gpu
read -r -p '空场 WalkStopStudent 的 PPO 权重路径 ' base
prefix=(trainreg run --)
common=(--task CHE-X2-Nav-GTrXL-v0 --device "cuda:$gpu" --rldevice "cuda:$gpu" --headless --enable_cameras --nav_video --kit_args="--/renderer/multiGpu/enabled=false --/plugins/carb.tasking.plugin/threadCount=6")
```

在确认免登记的机器上单独执行下行，作用范围仅为当前 Bash 会话。

```bash
prefix=()
```

训练 32 个并行环境，每轮 50 步，20 轮合计 32,000 个控制步。使用终端打印的 nav 目录定位本次 ppo_20.pt。该次运行的 student_episodes.csv 使用训练布局，只作为回归检查。

```bash
"${prefix[@]}" python -u scripts/train_amp.py "${common[@]}" --nav_stage ppo --nav_course pillar --num_envs 32 --max_iterations 20 --seed 42 --resume_ckpt "$base"
```

保持相同设备和环境，指定新的检查点和固定复验种子。先用同一组单柱布局做正常视觉与遮挡深度对照，再做转向、直行回归。每次输出一份 CSV、环境 0 的视频及轨迹。遮挡试验预期发生碰撞，只在仿真执行。核查 CSV 中的 status、held_s、bypass、post_x、post_y，不能仅用进程退出码计成功。

```bash
read -r -p '新训练的 CourseStudent 权重路径 ' student
evaluate_x2_course() {
    "${prefix[@]}" python -u scripts/train_amp.py "${common[@]}" --nav_stage eval --resume_ckpt "$student" --seed 20261223 "$@"
}
evaluate_x2_course --nav_course pillar --num_envs 20
evaluate_x2_course --nav_course pillar --num_envs 20 --nav_blind
evaluate_x2_course --nav_course turn --num_envs 50
evaluate_x2_course --nav_course straight --num_envs 20
```

对于绕过立柱后回正过晚的情形，以下两次评测保留全部神经网络参数，将回正窗口从越过估计柱心后 0.30 至 0.90 m 改为柱心前 0.05 m 至柱心后 0.67 m。在相同布局上复现后换独立种子。每次都会另存仅推理用的 course.pt，原训练检查点可继续训练。新版本只在检测到柱体时改变转向。

```bash
evaluate_x2_course --nav_course pillar --num_envs 20 --nav_early_return
"${prefix[@]}" python -u scripts/train_amp.py "${common[@]}" --nav_stage eval --resume_ckpt "$student" --seed 20261224 --nav_course pillar --num_envs 20 --nav_early_return
```

使用 CUDA TF32 录制的视频与轨迹需要区分计算精度和格式转换的影响。在 tmux 内按原评测批大小分别回放 TF32 和 FP32，并保留与检查点及输入轨迹哈希绑定的 cuda_replay.pt。对刚才的 20 环境试验，输入该次输出目录。若使用其他权重或环境数，替换检查点路径和 batch。

```bash
read -r -p '包含 course.pt 和 student_trace.pt 的目录 ' run
"${prefix[@]}" python scripts/export_x2_nav.py --student "$run/course.pt" --trace "$run/student_trace.pt" --cuda_replay "cuda:$gpu" --batch 20 --output "$run"
```

## Windows 本地 PowerShell

将检查点和对应的 student_trace.pt 放在本地 outputs 下。用相同种子、试验总数和布局复验。两端传感器噪声采用相同比例，各自独立抽样。脚本在任一回合失败时以 1 退出，逐回合结果见各目录的 episodes.csv。设置不同输出目录以保留旧结果。

```powershell
$python = 'D:\anaconda\envs\DRL_env\python.exe'
$student = Read-Host '本地 CourseStudent 权重路径'
$trace = Read-Host '同一权重产生的 student_trace.pt 路径'
$run = 'outputs/x2_nav_gtrxl/recheck'
foreach ($course in 'straight','turn','pillar') {
    $n = if ($course -eq 'turn') { 50 } else { 20 }
    & $python scripts/sim2sim/run_x2_nav.py --student $student --course $course --trials $n --noise --seed 20261223 --output "$run/$course"
}
& $python scripts/sim2sim/run_x2_nav.py --student $student --course pillar --trials 20 --noise --blind --seed 20261223 --output "$run/blind"
```

导出时需要可导入的 onnx 和 onnxruntime。若依赖位于独立目录，可仅对当前 PowerShell 指定 PYTHONPATH。导出过程在 CPU 逐帧比对独立递推的 PyTorch 和 ONNX Runtime 动作与缓存，包括回合重置、重复帧、丢帧与缓存填满。对 TF32 录制数据，指定上一步的参考文件，分别检查服务器 TF32 与录制动作、服务器 FP32 与本地 PyTorch 的一致性。两组阈值均为 0.001，CPU 上 PyTorch 对 ONNX 阈值为 0.0001。验证通过后生成 x2_nav.onnx 和 x2_nav.json。下行最后一条命令在 MuJoCo 中直接运行导出的 ONNX，使用第二组种子验证绕柱。

```powershell
$reference = Read-Host '匹配的 cuda_replay.pt 路径'
& $python scripts/export_x2_nav.py --student $student --trace $trace --reference $reference --output "$run/export"
& $python scripts/sim2sim/run_x2_nav.py --student "$run/export/x2_nav.onnx" --course pillar --trials 20 --noise --seed 20261224 --output "$run/onnx_pillar"
```

模型固定单机器人批量。输入为 103 维状态、两通道深度与有效掩码、采集步号、布尔重置标志，以及上一步返回的 cache、length、feature、stamp、landmark。初始 stamp 为 −1，其他缓存全零。无新深度时沿用原采集步号，重置后禁止送入前一回合的帧。输出为已限幅的 29 维归一化动作与下一步缓存，关节目标由默认姿态加动作乘缩放得到。模型文件不含低层电机驱动、急停或故障保护。
