# 灵犀 X2 Ultra 单道窄门通行

本阶段验证一个起步可见、位于起点和目标连线上的窄门。任务为 `CHE-X2-Nav-GTrXL-v0`。沿用[过梁阶段](X2_Nav_Beam.md)的头部深度相机、步态和停车控制。操作者给出目标，单个 DoorStudent 根据深度触发侧身、收臂、横移、出门回正和终点停车。侧移轨迹与收臂使用显式规则，PPO 负责微调。没有验证横向偏置门、转角后的门、复合走廊或实机。

## 感知与动作

- 门净宽 0.44 m，两侧各有宽 1.50 m、高 1.70 m 的实体门板。目标在前方 6 m，门心距起点 2.48 至 2.72 m，初始偏航为 ±0.05 rad 范围内的随机值。每批按种子和环境数固定布局。训练门厚 0.48 m，额外评测门厚 0.42 和 0.54 m。门厚指沿行进方向的长度。
- 头部俯仰关节目标 −0.30 rad，轴向深度 64 × 40，10 Hz。补边后输入 64 × 48 深度和有效掩码。控制频率 50 Hz，延迟一拍，丢帧率 3%，像素空洞率 1.5%。这套相机参数为仿真标定。
- [门框检测](../source/che_lab/che_lab/core/x2_door.py)在最初四个新鲜有效帧内寻找两侧近墙和中间缺口，按投影估算门前沿，加入相机前移量和标称半门厚。推理使用相对目标、里程计和视觉记忆。实际门厚、门心和环境编号不输入控制器。仿真仍需选择关卡来构建场景、设置头姿和判定结果。
- [DoorStudent](../source/rsl_rl_amp/rsl_rl_amp/modules/nav_gtrxl.py) 在 landmark 中保留类别 3、估计的门心至终点距离和接近方向。距门约 2.25 m 时开始转体，约 0.80 m 后完成。侧移时收臂并小幅前倾。骨盆越过估计门心 0.79 m 后开始回正，在随后 0.86 m 内平滑恢复。转身时不要求双侧门框一直可见。
- MuJoCo 配对组第 0 回合对原始射线逐帧复核，最后一次同时看到两侧门板在 2.60 s，骨盆进入中心判定区在 7.14 s，全部连杆原点满足出门条件在 10.06 s。其间仍可看到单侧门板。7.46 s 超过 32 帧深度缓存的标称 3.2 s，门定位信息单独保存，回合重置时清空。

## 通过条件

时限 28 s。骨盆位于门内、距中心平面小于 0.06 m 且偏航角正弦绝对值大于 0.94，才算侧身进入。此后所有连杆原点越过门后沿 0.20 m 前，离开侧身角度范围计提前回正。连杆原点用于估计全身出门，另行检查门板接触。两端都沿用过梁的头部保护球，Isaac Sim 检查每个控制周期内四个物理子步的接触力，MuJoCo 每 2 ms 检查接触对。碰撞、跌倒、提前回正、超时均失败。

终点须满足位置误差不超过 0.28 m、朝向误差小于 30°、骨盆高度至少 0.58 m 且重力投影 z 小于 −0.95。最近 0.2 s 水平速度模长均值不超过 0.05 m/s，绝对偏航角速度均值不超过 0.10 rad/s，连续保持 3 s。

## 训练与复测

以过梁阶段第 20 轮 BeamStudent 为起点，从冻结的 Posture-v2 第 2500 轮教师迁移侧移特征投影。提交 `f6aedfb` 上用 32 个环境、每轮 50 步运行 28 轮 PPO + AMP，共 44,800 个控制步。训练结束时关闭探索，在训练布局上完成 29/32。三次碰撞时骨盆横向偏移均约 +3.6 cm。

提交 `0f32f01` 将侧移时机身前向速度特征从 `1.8*y - 0.065` 改为 `2.8*y - 0.075`，仍限制在 ±0.15。正侧偏 3 cm、偏航 −90° 时，修正项由 −0.011 变为 +0.009，向门中心纠偏。保留同一份 PPO 权重，未重新训练。训练布局复测 32/32，原碰撞环境 18、24、29 全部通过。训练布局只用于复查故障。

Isaac Sim 种子 20270101 的配对比较中，修正前迁移初值通过 18/20，第 28 轮通过 19/20，失败均为碰撞。修正后两者都通过 20/20。该实验不能把全部改善归因于 PPO。下表统一使用修正后的第 28 轮策略，每个环境只计首回合。各厚度组的布局也有变化，不能单独推断厚度的因果影响。

| 组别 | 布局种子 | 门厚 | Isaac Sim | MuJoCo ONNX | MuJoCo 最小采样间距 |
| --- | --- | ---: | ---: | ---: | ---: |
| 配对复查 | 20270101 | 48 cm | 20/20 | 20/20 | 6.32 mm |
| 留出布局 | 20270105 | 48 cm | 20/20 | 20/20 | 4.30 mm |
| 薄门框 | 20270102 | 42 cm | 20/20 | 20/20 | 5.51 mm |
| 厚门框 | 20270103 | 54 cm | 20/20 | 20/20 | 3.95 mm |
| 遮挡深度 | 20270101 | 48 cm | 0/20 | 0/20 | 碰撞 |

留出布局的平均终点误差分别为 10.37 和 7.39 cm，含停稳的平均用时为 17.37 和 20.04 s。间距取 50 Hz 采样的碰撞表面最小距离，不代表连续时间下界。遮挡深度后 两个仿真器均未锁定门框，分别碰撞 20 次。MuJoCo 中左腕 18 次、左髋 2 次。关闭深度只用于仿真对照。空场、立柱和矮梁另用同一 ONNX 在 MuJoCo 中各通过 20/20，种子 20261225。各单障碍均为独立回合。

导出时复放留出组环境 0 的 874 个控制步及 232 个合成步。ONNX 与 CPU PyTorch 归一化动作最大绝对差 1.20 × 10⁻⁵ 以内，门记忆一致。CPU 与原始 TF32 记录直接比较最大差 0.0122，按原批量 20 分别核对，CUDA TF32 与原记录最大差 0.000226 以内，CUDA FP32 与 CPU 最大差 0.0000072 以内。

## Linux 服务器 SSH 终端（Bash）

在 CHE 项目根目录的 tmux 会话内操作，先检查可用显卡和已有的 yxm_fusion 环境。输入过梁阶段保存的 `ppo_20.pt` 完整路径。以下命令假定已按[过梁说明](X2_Nav_Beam.md)备好机器人资产、Posture-v2 权重和 AMP 数据。登记服务器保留 trainreg 前缀。

```bash
cd "$HOME/YXM/CHE" || exit 1
conda activate yxm_fusion
git status -sb
nvidia-smi
read -r -p '空闲 GPU 编号 ' gpu
read -r -p '过梁 PPO 权重路径 ' parent
prefix=(trainreg run --)
common=(--task CHE-X2-Nav-GTrXL-v0 --nav_course door --device "cuda:$gpu" --rldevice "cuda:$gpu" --headless --enable_cameras --nav_video --kit_args="--/renderer/multiGpu/enabled=false --/plugins/carb.tasking.plugin/threadCount=6")
```

仅在已确认免登记的机器上清空本次会话的登记前缀。

```bash
prefix=()
```

下行以门厚 0.48 m 启动 28 轮训练。按终端输出的 nav 目录查找 `door_initial.pt`、`training.csv` 和 `ppo_28.pt`。使用当前代码重新训练时将从第一轮起使用修正后的侧移公式。复验本次结果可跳过训练，直接使用本次第 28 轮检查点。

```bash
"${prefix[@]}" python -u scripts/train_amp.py "${common[@]}" --nav_stage ppo --resume_ckpt "$parent" --num_envs 32 --seed 42 --max_iterations 28
```

用新进程评测 20 个环境。第二条评测命令遮挡深度，作为配对组的失效对照。对照组与正常组需使用相同布局种子。正常组将种子和门厚分别替换为表中对应值即可复查其余布局。`student_episodes.csv` 保存全部首回合，`student_door.csv`、`student_trace.pt`、`student.mp4` 对应环境 0。

```bash
read -r -p '本次窄门 ppo_28.pt 路径 ' student
evaluate=(--nav_stage eval --resume_ckpt "$student" --num_envs 20 --max_iterations 1)
"${prefix[@]}" python -u scripts/train_amp.py "${common[@]}" "${evaluate[@]}" --seed 20270101 --door_thickness 0.48
"${prefix[@]}" python -u scripts/train_amp.py "${common[@]}" "${evaluate[@]}" --seed 20270101 --door_thickness 0.48 --nav_blind
```

选择正常视觉留出组的评测目录，按原环境批量生成 `cuda_replay.pt`。使用同一检查点、轨迹和回放文件进行导出验证。

```bash
read -r -p '正常视觉评测目录 ' eval_dir
"${prefix[@]}" python scripts/export_x2_nav.py --student "$student" --trace "$eval_dir/student_trace.pt" --cuda_replay "cuda:$gpu" --batch 20 --output "$eval_dir"
```

## Windows 本地 PowerShell

在 CHE 根目录使用已有 DRL_env，确保当前进程可以导入 MuJoCo、onnx 和 onnxruntime。运行单测并指定下载的检查点与留出组目录。成功时生成带显式记忆的 `x2_nav.onnx` 和含相机参数、动作映射、校验结果的 `x2_nav.json`。

```powershell
$python = 'D:\anaconda\envs\DRL_env\python.exe'
& $python -m pytest -q tests/test_x2_door.py tests/test_x2_course.py tests/test_x2_beam.py tests/test_x2_nav.py tests/test_x2_generalized_nav.py
$student = Read-Host '本地 ppo_28.pt 路径'
$traceDir = Read-Host '含 student_trace.pt 与 cuda_replay.pt 的本地目录'
$out = 'outputs/x2_nav_gtrxl/door_recheck'
& $python scripts/export_x2_nav.py --student $student --trace "$traceDir/student_trace.pt" --reference "$traceDir/cuda_replay.pt" --output "$out/export"
```

用导出的模型在 MuJoCo 按 500 Hz 物理步长闭环验证，开启深度丢帧和空洞。每组保存 `episodes.csv`、逐步轨迹、深度与姿态。只要有失败回合，脚本就返回 1，包括预期碰撞的遮挡组。

```powershell
$model = "$out/export/x2_nav.onnx"
& $python scripts/sim2sim/run_x2_nav.py --student $model --course door --trials 20 --seed 20270105 --noise --door_thickness 0.48 --output "$out/holdout"
& $python scripts/sim2sim/run_x2_nav.py --student $model --course door --trials 20 --seed 20270101 --noise --door_thickness 0.48 --output "$out/pair"
& $python scripts/sim2sim/run_x2_nav.py --student $model --course door --trials 20 --seed 20270101 --noise --door_thickness 0.48 --blind --output "$out/blind"
```
