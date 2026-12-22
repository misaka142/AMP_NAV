# X2 抬头观测、下蹲过梁与恢复直立

任务为 CHE-X2-Nav-GTrXL-v0。先完成[直立导航训练](X2_Nav_Course.md)，这里使用带右侧绕行补偿的 CourseStudent 训练检查点 ppo_20.pt。不要使用仅供推理的 course.pt 继续训练。

## 仿真范围

- [终点航向修正](X2_Nav_Course.md#策略与场景)使用原有的相对航向观测。对第 20 轮 PPO 权重复测时，种子 20261226 的第 18 号环境从超时变为 12.40 s 完成，终点误差 10.33 cm。种子 20261225 的 20 个回合修正前后均完成，平均终点误差从 7.55 cm 增至 10.95 cm。两个种子各用 20 个环境，结果只对应本次仿真。
- 目标在前方 3.65 m。每个环境随机采样一根横梁，中心纵向位置 1.64 至 1.80 m，长 2.40 m，厚度和高度均为 0.28 m，梁下净高 1.15 至 1.18 m。环境索引和种子确定布局，重置不会重采几何。时限 20 s，包含终点保持阶段。每个仿真器内渲染和碰撞共用同一梁体。
- 前视深度相机保持原有的外参和标称视场。该关卡从初态把锁定的头部俯仰关节目标设为 −0.30 rad，使梁底出现在视野上方。控制网络仍输出 29 个关节动作。旧任务和旧检查点默认头部角度不变。名义相机参数、里程计和抬头姿态仅用于仿真，尚未在真机校准。
- 简化 URDF 的 head_pitch_link 没有碰撞体。该关卡给它附加半径 0.105 m 的不可见球形碰撞体，覆盖本地头部 STL 的最大顶点半径 0.1023 m。MuJoCo 保留原厂头部圆柱，额外的球只与场景障碍相互作用。Isaac Sim 每个控制步检查 4 个物理子步内的梁体接触力，MuJoCo 每个 2 ms 物理步检查接触对。
- 骨盆高度不高于 0.52 m 且头部在梁下水平范围内、球顶低于梁底时才登记穿越。全部连杆原点越过梁后沿 0.20 m 后才允许计时。该裕量是出梁判据的近似值，物理碰撞独立判失败。半径 0.28 m 内须连续 3 s 直立，骨盆至少 0.58 m，重力投影 z 小于 −0.95。0.2 s 滑动窗口内水平速度模长均值不超过 0.05 m/s，偏航角速度绝对值均值不超过 0.10 rad/s。
- min_head_gap_m 为头部球与梁纵向范围重叠时，按 50 Hz 采样的最小垂直间距。shoulder_origin 和 torso_origin 表示连杆原点高度，不能当作表面净空。MuJoCo 额外记录最近碰撞体表面间距 min_surface_gap_50hz_m、碰撞连杆和推理耗时。

## 训练与观测

冻结的 Posture-v2 教师先使用几何真值示范，接近横梁时由 0.50 m/s、0.64 m 平滑切到 0.34 m/s、0.47 m。首次升级到 BeamStudent 时会检查教师完整回合，若没有合格轨迹即停止。筛选依据沿用终点、跌倒、接触、峰值速度、滑移和深度覆盖标准。教师记录用于诊断和检查场景可行性。学生继承上阶段的步态网络和 GTrXL，使用冻结教师首层的速度、高度和姿态投影初始化下蹲响应，随后独立执行 PPO + AMP。此过程未用新轨迹额外训练行为克隆。

学生从前四个有效深度帧中检测近处宽横带，取有效掩码和轴向深度估算梁心至目标的距离。landmark 的首分量为 2 时表示横梁，±1 表示立柱绕行，0 表示尚未锁定。后续按相对目标和里程计计算前进量。在梁心前约 1.24 m 开始下蹲，用 0.50 m 完成姿态切换，骨盆越过估计梁心 0.46 m 后才开始恢复，经过 0.40 m 恢复直立。规则仅针对起步可见的孤立障碍，未估计任意障碍的可通行高度。没有视觉时继续前行的消融测试只允许在仿真中使用。

## Linux 服务器 SSH 终端（Bash）

在项目根目录的 tmux 会话内运行。先核对 Git 版本、显卡与已有环境，输入上一阶段的 PPO 文件路径和可用 GPU 编号。保留需要登记的服务器上的 trainreg 前缀，密钥只在本人交互终端输入。

```bash
cd "$HOME/YXM/CHE" || exit 1
git status -sb
conda activate yxm_fusion
nvidia-smi
read -r -p 'GPU 编号 ' gpu
read -r -p '上一阶段 PPO 训练权重路径 ' parent
prefix=(trainreg run --)
common=(--task CHE-X2-Nav-GTrXL-v0 --nav_course beam --device "cuda:$gpu" --rldevice "cuda:$gpu" --headless --enable_cameras --nav_video --kit_args="--/renderer/multiGpu/enabled=false --/plugins/carb.tasking.plugin/threadCount=6")
```

仅在已确认免登记的服务器上，使用以下命令清空本会话的登记前缀。

```bash
prefix=()
```

下行先保存教师记录和转换后的初始权重，再训练 32 环境 × 50 控制步 × 20 轮，最后关闭探索评测。按终端 nav 路径查找 teacher_episodes.csv、beam_initial.pt、training.csv、ppo_20.pt 和 student_episodes.csv。

```bash
"${prefix[@]}" python -u scripts/train_amp.py "${common[@]}" --nav_stage ppo --resume_ckpt "$parent" --num_envs 32 --seed 42 --max_iterations 20
```

指定本轮训练目录，保持新布局种子和试验数一致。独立评测及遮挡对照各输出一组记录，student_beam.csv、student_trace.pt、student.mp4 仅对应环境 0。student_episodes.csv 覆盖所有环境。

```bash
read -r -p '本轮训练输出目录 ' train_dir
for opt in normal blind; do
    flags=()
    if [ "$opt" = blind ]; then flags=(--nav_blind); fi
    "${prefix[@]}" python -u scripts/train_amp.py "${common[@]}" --nav_stage eval --resume_ckpt "$train_dir/ppo_20.pt" --num_envs 20 --seed 20261225 "${flags[@]}"
done
```

为排除 TF32 和 FP32 的精度差异，指定正常视觉评测目录，按原批量宽度进行两种精度的动作回放，生成 cuda_replay.pt。

```bash
read -r -p '正常视觉独立评测目录 ' eval_dir
"${prefix[@]}" python scripts/export_x2_nav.py --student "$train_dir/ppo_20.pt" --trace "$eval_dir/student_trace.pt" --cuda_replay "cuda:$gpu" --batch 20 --output "$eval_dir"
```

## Windows 本地 PowerShell

在 CHE 根目录用已有 DRL_env 运行回归测试，指定已下载权重和评测目录。导出时确保当前进程可导入 onnx 和 onnxruntime。每组复验输出独立的 episodes.csv，以及每次试验的原始深度和逐步记录。任一未完成回合会使复验脚本返回 1，包括预期碰撞的消融测试。

```powershell
$python = 'D:\anaconda\envs\DRL_env\python.exe'
& $python -m pytest -q tests/test_x2_beam.py tests/test_x2_course.py tests/test_x2_nav.py
$student = Read-Host '本地 ppo_20.pt 路径'
$traceDir = Read-Host '正常视觉评测文件目录'
$out = 'outputs/x2_nav_gtrxl/beam_recheck'
& $python scripts/export_x2_nav.py --student $student --trace "$traceDir/student_trace.pt" --reference "$traceDir/cuda_replay.pt" --output "$out/export"
& $python scripts/sim2sim/run_x2_nav.py --student "$out/export/x2_nav.onnx" --course beam --trials 20 --seed 20261225 --noise --output "$out/visible"
& $python scripts/sim2sim/run_x2_nav.py --student "$out/export/x2_nav.onnx" --course beam --trials 20 --seed 20261225 --noise --blind --output "$out/blind"
```
