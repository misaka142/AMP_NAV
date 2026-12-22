# `CHE`：面向 Unitree G1 与智元灵犀 X2 的人形机器人多姿态自主避障导航系统

灵犀 X2 头部深度相机路线见 [端到端单策略开发与闭环验收](docs/X2_Nav_EndToEnd.md)。当前已在 MuJoCo 内验证前方偏置目标、视觉下蹲和过梁后停车。高摩擦、受推与传感扰动的分组结果和失效边界见 [X2 平衡验收](docs/X2_Nav_Balance.md)。强侧推、斜推与双冲击训练入口见 [X2 抗扰 PPO](docs/X2_Nav_Impulses.md)。连续路线仍待验证。

## 必读：课题目标与验收指标

> **课题任务**：面向人形机器人自主导航任务，利用强化学习、模仿学习、生成式等模型，使人形机器人完成点到点的避障导航任务。感知可使用深度相机或者雷达，实现人形机器人侧身、下蹲前进等姿态完成避障导航任务。前期可通过简单的分层策略实现，后期实现单个 policy 或者上层 generator + 下层 tracker 的方式实现多场景导航任务（参考 MotionBricks 与 Kimodo），并完成 Sim-to-Sim 的迁移。前期建议使用 G1，效果较好可以迁移到灵犀 X2 上，可帮助在灵犀 X2 上部署真机。
>
> **拓展方向**：如若有兴趣可与操作任务相结合，实现自主的导航避障 + 操作，如自主搬运、自主抓取。

**四项核心验收指标与当前方案对应关系**：
1. **基于 AMP 实现简单的直立行走速度控制任务与分层导航**：对应 `CHE-{G1,X2}-AMP-Vel-v0` + 10Hz 分层规划器（`hierarchical_vel`）。
2. **针对多姿态避障场景进行训练**：对应分层 5D 多姿态 AMP（`CHE-{G1,X2}-AMP-Posture-v0`）、端到端 105 束 3D 射线单策略（`CHE-{G1,X2}-Nav-Perceptive-v0`）、以及 10Hz 场景条件扩散 Generator + 50Hz 纯本体 SuperMimic Tracker（`scripts/train_generator.py` + `scripts/train_supermimic_tracker.py`）。
3. **完成 Sim-to-Sim 的迁移**：对应 `scripts/sim2sim/run_mujoco_nav.py`（IsaacLab PhysX 导出策略 → MuJoCo 500Hz 真实动力学闭环验收，覆盖 G1 与灵犀 X2）。
4. **可帮助完成灵犀 X2 的真机验证**：对应 `deploy/agibot_x2/x2_deploy_bridge.py`（31 电机含头部关节重排、`BOOT_RAMP → ACTIVE_POLICY → DAMPING_ESTOP` 安全急停状态机与实时点云转 105 束射线接口；真机前仍需补齐域随机化与官方 `AimDK_X2` / ROS 2 通信回调）。

---

本工程基于开源 **`Renforce-Dynamics/beyondAMP`**（`IsaacLab v2.3.0` + `rsl_rl_amp`）深度改造，融合 **Kimodo** 的根-体两阶段解耦扩散思想与 **MotionBricks** 的实时流式原语生成范式，实现人形机器人通过**直立绕行、低头深蹲（过悬空矮梁）、转体 90° 收臂侧身蟹行（过窄门缝）**完成点到点三维避障导航，并原生支持 **Unitree G1 → 智元灵犀 X2（`AgibotTech/agibot_x2_urdf`）** 跨机型迁移、**MuJoCo 500Hz Sim-to-Sim** 异构验证及真机安全部署桥接。

> **验证边界说明**：本仓库已完成本地 Windows `DRL_env`（PyTorch CUDA + MuJoCo 4.0）全套核心算法测试、三维射线几何同构验证、10Hz 条件扩散运动生成器训练收敛，以及 G1 与灵犀 X2 在 MuJoCo 复合障碍跑道（矮梁+窄门+立柱）的闭环测试；完整 `IsaacLab v2.3.0` 大规模强化学习策略权重需按标准工作流在组内 Linux GPU 服务器上完成长周期训练后下载回本地验收。

---

## 一、核心工程目录结构

```text
D:\robot\rework\CHE\
├── AGENTS.md                            # 研发工作流、服务器 trainreg 登记与安全边界规范
├── README.md                            # 架构说明与 Windows / Linux 双端操作手册
├── .gitignore                           # 排除 descriptions/、data/、outputs/ 等大型资产
├── descriptions/robots/                 # 离线机器人模型资产（不提交 GitHub）
│   ├── g1/                              # Unitree G1 29-DoF URDF、网格与自动编译 MJCF
│   └── x2_ultra/                        # 智元灵犀 X2 官方 URDF、x2_ultra.xml 与网格
├── source/
│   ├── beyondAMP/                       # 改造增强版 beyondAMP（跨仿真器关节重排 + 3 姿态均衡采样）
│   ├── rsl_rl_amp/                      # 自包含 AMPPPO + 对抗判别器算法层
│   └── che_lab/
│       ├── che_lab/core/                # 零 IsaacLab 依赖核心库（跨机型配置、105 束 3D 射线感知、10Hz 规划器、扩散 Generator）
│       ├── che_lab/supermimic/          # 零 IsaacLab 依赖纯本体 SuperMimic 50Hz 通用跟踪器（双机型可微 FK + 71D SE(2) 世界模型 + 32 步 BPTT）
│       └── che_lab/tasks/               # IsaacLab v2.3.0 并行强化学习任务族（G1 & X2，29/23-DoF）
├── scripts/
│   ├── data_engine/
│   │   └── build_multiposture_motions.py# 多姿态（直立/中深蹲/侧身收臂）50Hz FK 烘焙与 G1->X2 重定向
│   ├── train_amp.py                     # 纯净 IsaacLab + beyondAMP 训练入口
│   ├── train_supermimic_tracker.py      # 纯净 IsaacLab + SuperMimic 32 步 BPTT 通用跟踪器训练入口
│   ├── collect_nav_rollouts.py          # 多姿态成功避障轨迹采集器
│   ├── train_generator.py               # 10Hz 两阶段场景条件扩散运动生成器训练入口
│   ├── export_onnx.py                   # 离线一键导出 TorchScript JIT / 纯 NumPy / ONNX / 元数据（兼容 rsl_rl_amp 与 SuperMimic）
│   ├── server/run_che_pipeline.sh       # 服务器多阶段串联训练脚本
│   └── sim2sim/
│       ├── run_mujoco_nav.py            # 本地 Windows MuJoCo 500Hz 多姿态避障闭环评测与 3D 可视化
│       └── play_motion_dataset.py       # 本地 Windows MuJoCo 3D 多姿态动作数据集回放查看器
├── deploy/agibot_x2/x2_deploy_bridge.py # 智元灵犀 X2 真机部署控制器（含平滑归位与倾角阻尼急停状态机）
└── tests/
    ├── test_che_full_pipeline.py        # 12 项端到端核心与 Sim-to-Sim 验证测试套件
    └── test_supermimic_tracker.py       # 7 项纯本体 SuperMimic 通用跟踪器与闭环联调测试套件
```

---

## 二、可执行命令详解（严格区分本地 Windows 与 Linux 服务器）

### 2.1 本地开发、动作库烘焙与 MuJoCo 闭环验证（Windows 本地 PowerShell）

> 使用本机既有 `D:\anaconda\envs\DRL_env\python.exe`，无需安装或改动任何既有包。

#### （1）烘焙 G1 与灵犀 X2 的 50Hz 多姿态参考动作库
```powershell
& "D:\anaconda\envs\DRL_env\python.exe" "D:\robot\rework\CHE\scripts\data_engine\build_multiposture_motions.py"
```
- **作用**：从 `LAFAN1` G1 动捕提取直立步态，结合双足接地高程锚定与前倾质心平衡变换生成中蹲/深蹲前进、左右收臂侧身蟹行与过渡动作，并通过解析运动学重定向同步生成灵犀 X2 动作库。
- **关键参数含义**：可选 `--kimodo_dir <路径>` 额外并入 `Kimodo-G1` 离线生成的 CSV 轨迹；`--out_dir` 指定输出目录（默认 `data/motions`）。
- **预期结果**：在 `data/motions/g1/` 与 `data/motions/x2_ultra/` 下各生成 8 个 `.npz` 文件，深蹲轨迹真实头顶高度压低至 `0.93~0.95 m` 以下。

#### （2）运行 12 项全链路核心与双机型 Sim-to-Sim 自动化测试
```powershell
& "D:\anaconda\envs\DRL_env\python.exe" "D:\robot\rework\CHE\tests\test_che_full_pipeline.py"
```
- **作用**：一次性验证 G1/X2 29/23-DoF 映射、PyTorch GPU 射线与 MuJoCo `mj_multiRay` `<1e-4m` 同构、悬空矮梁/窄门净空识别、4 模式观测同构、`beyondAMP` + `AMPPPO` 梯度更新、10Hz 扩散 Generator 推理、500Hz 动力学站立、G1 与灵犀 X2 三维复合走廊零碰撞通行及真机急停状态机。
- **参数含义**：无参数直接执行，自动在临时目录测试导出回环。
- **预期结果**：依次输出 `[PASS] Test 01` 至 `[PASS] Test 12`，末尾打印 `ALL 12 CHE MULTI-POSTURE HUMANOID NAVIGATION & SIM2SIM TESTS PASSED SUCCESSFULLY!`。

#### （2B）运行 7 项纯本体 SuperMimic 通用跟踪器单元测试（Windows 本地 PowerShell）
```powershell
& "D:\anaconda\envs\DRL_env\python.exe" "D:\robot\rework\CHE\tests\test_supermimic_tracker.py"
```
- **作用**：在本地 GPU/CPU 上无需启动 IsaacLab 即可完整验证双机型可微 FK、$SE(2)$ 世界模型与 8 步拟合收敛、深蹲/侧身软终止防误杀、32 步 BPTT 闭环更新、与 MuJoCo 500Hz `generator_tracker` 的零修改联调兼容性，以及源码纯净度与既有 12 项回归测试。
- **参数含义**：无参数直接执行，自动检测本地 CUDA GPU 并执行全部 7 项验证。
- **预期结果**：依次打印 `[PASS] Test SM-01` 至 `[PASS] Test SM-07`。

#### （3）在 MuJoCo 3D 窗口查看多姿态参考动作数据集效果（Windows 本地 PowerShell）
```powershell
& "D:\anaconda\envs\DRL_env\python.exe" "D:\robot\rework\CHE\scripts\sim2sim\play_motion_dataset.py" `
  --robot g1 `
  --clip all
```
- **作用**：在 MuJoCo 交互 3D 窗口中以 50Hz 真实速率轮播 `data/motions/g1/`（或 `--robot x2` 对应 `data/motions/x2_ultra/`）内的全部 8 段多姿态参考动作（直立走、中蹲、深蹲、蹲起过渡、左右侧身蟹行），实时打印骨盆与头顶高度并自动跟随镜头。
- **关键参数含义**：`--robot` 可选 `g1` 或 `x2`；`--clip` 可选 `all` 或具体动作名（如 `crouch_walk_deep`、`crouch_transition`、`sidestep_left`、`upright_walk_00`）；`--scenario` 可选 `empty` / `low_overhang` / `narrow_gap` 叠加障碍物参照；`--speed` 控制回放倍速。
- **预期结果**：弹出 MuJoCo 3D 窗口流畅回放各姿态动作，终端依次打印每个动作片段的姿态类别与 `pelvis_z` / `head_apex_z` 范围。

#### （4）启动 MuJoCo 三维复合避障走廊闭环评测（支持弹出 3D 交互窗口）
```powershell
& "D:\anaconda\envs\DRL_env\python.exe" "D:\robot\rework\CHE\scripts\sim2sim\run_mujoco_nav.py" `
  --robot g1 `
  --scenario mixed_corridor `
  --arch kinematic_closed_loop `
  --viewer
```
- **作用**：在包含 `0.98m` 悬空矮梁、`0.40m` 窄门缝与中心立柱的 MuJoCo 场景中评测多姿态避障导航（下载服务器训练权重后可将 `--arch` 切换为 `hierarchical_vel`、`hierarchical_posture`、`single_perceptive` 或 `generator_tracker` 并传入 `--policy_ckpt`）。
- **关键参数含义**：`--robot` 可选 `g1` 或 `x2`（切换智元灵犀 X2）；`--dof_mode` 可选 `29` 或 `23`；去掉 `--viewer` 可在无头模式下快速输出定量指标。
- **预期结果**：弹出 MuJoCo 3D 窗口展示机器人遇到矮梁自动深蹲钻过、遇到窄门自动转体 90° 侧身通过、绕过立柱抵达绿球终点，终端打印 `reached_goal=True | obstacle_contacts=0`。

---

### 2.2 服务器并行强化学习训练与权重回传（组内 Linux GPU 服务器 SSH 终端 Bash）

#### （1）首次挂载 `CHE` 子包并上传离线资产与动作库
在 **Windows 本地 PowerShell** 将大文件目录 `descriptions/` 与 `data/` 通过 `scp` 传至服务器仓库目录后，在 **Linux 服务器 SSH 终端（Bash）** 执行一次无依赖可编辑挂载（保护 `yxm_fusion` 既有依赖）：
```bash
source /home/airsea/YXM/env.sh 0
cd /home/airsea/YXM/CHE
pip install --no-deps -e source/beyondAMP -e source/rsl_rl_amp -e source/che_lab
```
- **作用**：将 `beyondAMP`、`rsl_rl_amp` 与 `che_lab` 注册到 `yxm_fusion` 环境，不触碰 PyTorch 或 IsaacLab 既有包版本。
- **预期结果**：提示 `Successfully installed beyondAMP rsl_rl_amp che_lab`。

#### （2）在 `tmux` 中经 `trainreg` 认证启动各阶段强化学习训练
```bash
nvidia-smi --query-gpu=index,name,memory.used,memory.free,utilization.gpu --format=csv
tmux new -s che_g1_train

source /home/airsea/YXM/env.sh 2
cd /home/airsea/YXM/CHE
trainreg run -- python -u scripts/train_amp.py \
    --task CHE-G1-Nav-Perceptive-v0 \
    --num_envs 4096 \
    --headless
```
- **作用**：挑选空闲 RTX 4090（示例为 `2` 号卡），经 `trainreg` 登记认证后启动 4096 并行环境的 G1 多姿态三维射线感知避障训练。
- **关键参数含义**：
  - `--task`：按阶段切换任务 ID：
    - 验收指标 1（直立速度控制）：`CHE-G1-AMP-Vel-v0`（灵犀 X2 为 `CHE-X2-AMP-Vel-v0`）
    - 验收指标 2A（5D 多姿态条件 AMP）：`CHE-G1-AMP-Posture-v0`（灵犀 X2 为 `CHE-X2-AMP-Posture-v0`）
    - 验收指标 2B（端到端 3D 感知避障单策略）：`CHE-G1-Nav-Perceptive-v0`（23-DoF 手腕冻结版为 `CHE-G1-23DoF-Nav-Perceptive-v0`，灵犀 X2 为 `CHE-X2-Nav-Perceptive-v0`）
    - Phase 3 下层全身跟踪器：`CHE-G1-AMP-Tracker-v0`
  - `--num_envs`：并行环境数量（单张 RTX 4090 48GB 推荐 `4096`）。
- **预期结果**：按终端提示输入个人训练密钥并确认后开始训练，每 200 轮在 `outputs/logs/<experiment>/<timestamp>/` 下自动保存 `model_*.pt`，训练结束自动导出 `exported/policy_jit.pt` 与 `policy.onnx`。

#### （2B）服务器启动 SuperMimic 通用多姿态 Tracker 训练（Linux 服务器 SSH 终端 Bash）
```bash
tmux new -s che_sm_tracker
source /home/airsea/YXM/env.sh 2
cd /home/airsea/YXM/CHE

trainreg run -- python -u scripts/train_supermimic_tracker.py \
    --task CHE-G1-AMP-Tracker-v0 \
    --num_envs 4096 \
    --max_iterations 3000 \
    --compile \
    --headless
```
- **作用**：在空闲 RTX 4090 上利用零断点编译的 32 步可微世界模型 BPTT 极速训练 G1 多姿态（直立+深蹲+侧身）50Hz 通用全身跟踪器（迁移灵犀 X2 时将 `--task` 换为 `CHE-X2-AMP-Tracker-v0`，23-DoF 手腕冻结版为 `CHE-G1-23DoF-Tracker-v0` / `CHE-X2-23DoF-Tracker-v0`）。
- **关键参数含义**：`--compile` 开启世界模型多步损失与 32 步想象推演的 PyTorch 2.7 编译融合加速；`--max_iterations 3000` 为多姿态库推荐收敛轮数；`--num_envs 4096` 为单张 48GB RTX 4090 推荐并行环境数。
- **预期结果**：训练完成后在 `outputs/logs/che_sm_tracker_<robot>_<dof>dof/<TIMESTAMP>/exported/` 下自动导出 `policy_jit.pt`（及 `policy.onnx` 与 `deploy_meta.json`），下载回本地即可配合 `outputs/ckpts/generator_g1_29dof.pt` 在 `run_mujoco_nav.py --arch generator_tracker` 中执行生成式多姿态避障闭环评测。

#### （3）下载权重回本地并做 MuJoCo 500Hz 异构动力学验收（Windows 本地 PowerShell）
```powershell
scp <SERVER_USER>@<SERVER_HOST>:/home/airsea/YXM/CHE/outputs/logs/che_g1_perceptive_nav_29dof/<TIMESTAMP>/exported/policy_jit.pt `
  "D:\robot\rework\CHE\outputs\ckpts\"

& "D:\anaconda\envs\DRL_env\python.exe" "D:\robot\rework\CHE\scripts\sim2sim\run_mujoco_nav.py" `
  --robot g1 `
  --scenario mixed_corridor `
  --arch single_perceptive `
  --policy_ckpt "D:\robot\rework\CHE\outputs\ckpts\policy_jit.pt" `
  --viewer
```
- **作用**：将服务器 `IsaacLab` PhysX 训练导出的策略下载回本地 Windows，在独立 `MuJoCo` 500Hz 引擎中完成 Sim-to-Sim 多姿态避障闭环验证。
- **预期结果**：机器人由 500Hz PD 力矩驱动在 MuJoCo 复合障碍走廊中完成自主避障导航并打印定量评估报告。
