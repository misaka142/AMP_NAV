# `CHE` 项目黄金点 A 修改方案：基于纯本体 `SuperMimic` 加速多姿态 `50Hz Universal Tracker`

> **面向编码智能体（Coding Agent）的执行说明**
> - 本文档为 `D:\robot\rework\CHE` 项目 **Phase 3 下层 `50Hz Universal Whole-Body Tracker` 替换为 `SuperMimic`（可微世界模型 32 步想象展开 BPTT）** 的完整工程技术规范。
> - 请严格遵循 **KISS 原则**、项目根目录 [AGENTS.md](file:///D:/robot/rework/CHE/AGENTS.md) 安全与环境规范，在不破坏现有 12 项已通过测试（[test_che_full_pipeline.py](file:///D:/robot/rework/CHE/tests/test_che_full_pipeline.py)）的前提下完成新增模块编写与本地验证。

---

## 一、改造目标与架构边界

### 1.1 为什么只替换 Phase 3 `Universal Tracker`（黄金点 A）？
1. **保留现有 `beyondAMP` 模块不动**：Phase 1（`CHE-*-AMP-Vel-v0`，对应验收指标 1“基于 AMP 的直立速度控制与分层导航”）与 Phase 2（`CHE-*-AMP-Posture-v0` / `CHE-*-Nav-Perceptive-v0`）保持原样，不改动 `source/beyondAMP` 与 `source/rsl_rl_amp` 既有逻辑。
2. **精准发挥 `SuperMimic` 的一阶梯度加速优势**：
   - 在 `10Hz SceneConditionedMotionGenerator + 50Hz Universal Tracker` 分层架构中，**三维障碍物感知（105 束多层射线）完全由上层 10Hz 扩散 `Generator` 处理**；
   - 下层 `50Hz Universal Tracker` 运行在**纯本体动力学空间**（仅负责高精度、抗干扰地物理跟踪上层发来的直立走、头顶 `0.82m` 深蹲前进、转体 90° 侧身蟹行及姿态过渡轨迹）。
   - 剥离外部非凸障碍物射线后，纯本体局部动力学具备严格的 **$SE(2)$ 平移与偏航不变性**，MLP 世界模型拟合极准；利用 $H=32$ 步可微想象展开 BPTT 直接反传一阶解析跟踪梯度，相比无模型 PPO 收敛速度提升 $3\sim 5$ 倍，且深蹲与过渡态无抖动，后续还可无缝并入 [fusion](file:///D:/robot/rework/fusion/README.md) 的搬箱子轨迹扩展移动操作。

### 1.2 上下游零断裂接口契约（硬性约束）
新实现的 `SuperMimic` Tracker **必须 100% 兼容 `CHE` 现有的观测、导出、Sim2Sim 与真机部署接口**：
- **策略输入观测 `obs`**：严格复用 [obs_builder.py](file:///D:/robot/rework/CHE/source/che_lab/che_lab/core/obs_builder.py) 中 `mode="universal_tracker"` 的精确布局（维度 `10 + 4 * D`，其中 `D = spec.num_actions` 为 `29` 或 `23`）：
  ```text
  [0:3]         base_ang_vel_b * 0.25          (3D, rad/s)
  [3:6]         projected_gravity_b            (3D, unit vector)
  [6:10]        ref_root_delta_4d              (4D: [dx_b, dy_b, target_pelvis_z, dyaw_b])
  [10:10+D]     ref_joint_pos_rel              (D:  q_ref_active - q0_active)
  [10+D:10+2D]  joint_pos_rel                  (D:  q_active - q0_active)
  [10+2D:10+3D] joint_vel_active * 0.05        (D:  qd_active * 0.05)
  [10+3D:10+4D] last_action                    (D:  a_{t-1})
  ```
- **策略输出动作 `raw_action`**：维度 `(..., D)`，经 `EmbodimentSpec.expand_action_to_29dof_target(raw_action)` 映射为 29 关节目标角 $q_{\text{des}} = q_0 + \text{scale} \odot a$（冻结手腕自动锁在 $q_0$）。
- **权重导出兼容**：导出为单输入 `obs` $\to$ 单输出 `actions` 的 `policy_jit.pt`、`policy_mlp_numpy.npz` 与 `policy.onnx`，确保 [run_mujoco_nav.py](file:///D:/robot/rework/CHE/scripts/sim2sim/run_mujoco_nav.py)（`--arch generator_tracker`）与 [x2_deploy_bridge.py](file:///D:/robot/rework/CHE/deploy/agibot_x2/x2_deploy_bridge.py) **零代码修改直接加载运行**。

---

## 二、可复用的本地参考源码（请先阅读再编码）

编码前请按需查阅本地已验证的两套 SuperMimic 实现，提取纯本体精华，**切勿把 `fusion` 中的 13D 箱子状态（`OBJ_SDIM`）带入 `CHE`**：
1. [allmimic/kinematics.py](file:///D:/robot/rework/allmimic-main/allmimic/kinematics.py) 与 [allmimic/rotations.py](file:///D:/robot/rework/allmimic-main/allmimic/rotations.py)：从已编译的 MuJoCo `MjModel` 构建按树深度 $O(\text{depth})$ 分层向量化的纯 PyTorch 可微正向运动学 `TreeKinematics`。
2. [fusion/.../supermimic/networks.py](file:///D:/robot/rework/fusion/source/sugar_rl/sugar_rl/supermimic/networks.py) 与 [fusion/.../supermimic/trainer.py](file:///D:/robot/rework/fusion/source/sugar_rl/sugar_rl/supermimic/trainer.py)：`RunningMeanStd`、CUDA `bfloat16` 混合精度 MLP、`0.625` 四子步梯形积分、`TwinCritic` 可达值域截断（`value_clip`）及零 Graph-Break `torch.compile` 想象步内核。

---

## 三、文件变更与模块详细设计清单

```mermaid
flowchart LR
    subgraph Existing["CHE 既有模块 (保持不变)"]
        Gen["10Hz SceneConditionedMotionGenerator"]
        Obs["obs_builder.py (10+4D universal_tracker)"]
        MJ["mjcf_builder.py (G1 & 灵犀 X2 MjModel)"]
        Sim2Sim["run_mujoco_nav.py (--arch generator_tracker)"]
    end

    subgraph NewSM["新增 che_lab.supermimic 子包"]
        FK["rotations_and_fk.py (基于 MjModel 的双机型可微 FK)"]
        WM["wm_and_networks.py (71D 纯本体 SE2 世界模型 + Actor + TwinCritic)"]
        TR["replay_and_trainer.py (GPU 序列池 + 8步 WM + 32步 BPTT)"]
        CLI["scripts/train_supermimic_tracker.py"]
    end

    MJ -->|"提取刚体树拓扑"| FK
    FK --> TR
    WM --> TR
    Obs --> WM
    CLI --> TR
    TR -->|"导出同构 JIT / NumPy / ONNX"| Sim2Sim
    Gen -->|"50Hz 插值参考帧"| Sim2Sim
```

### 3.1 新增模块 1：`source/che_lab/che_lab/supermimic/rotations_and_fk.py`
**职责**：零 IsaacLab 依赖的纯 PyTorch 旋转矩阵算子与跨机型（G1 & 灵犀 X2）分层可微正向运动学。
1. **核心旋转函数（全 FP32 无奇异点实现）**：
   - `quat_wxyz_to_rotmat(q)`、`rotmat_to_quat_wxyz(R)`、`axis_angle_to_rotmat(w)`（小角度 `<1e-5` 用泰勒展开保证零角梯度有限，参考 `fusion/.../rotations.py`）；
   - `heading_rotmat(R)`：从根部旋转矩阵提取纯水平偏航旋转矩阵 $R_{\text{yaw}} \in SO(3)$（消除俯仰/横滚，构建 $SE(2)$ 局部系）；
   - `rot6d_from_mat(R)`：取旋转矩阵前两列展平为 6D 连续旋转表征。
2. **双机型通用可微运动学 `DifferentiableMjTreeKinematics(nn.Module)`**：
   - 初始化输入：`robot_name: str` (`"g1"` 或 `"x2"`)、`dof_mode: int` (`29` 或 `23`)、`device`。
   - 内部调用 `build_arena_mjcf(robot_name, scenario="empty")` 获取 `MjModel`，遍历属于浮动基座 `pelvis`（`root_body=1`）的所有子刚体：
     - **关键适配细节**：与 `allmimic` 不同，G1（如 `head_link`、`rubber_hand`）和灵犀 X2（如 `imu_in_*_link`）存在 `m.body_jntnum[b] == 0` 的固定子连杆，以及灵犀 X2 存在 2 个头部铰链（`head_yaw_joint`、`head_pitch_joint`）。解析时：
       - 若 `body_jntnum[b] == 0` 或关节不在 `CANONICAL_29DOF_JOINTS` 中（如头部锁零关节），标记该连杆局部关节索引为 `-1`（正向传播时局部关节旋转取单位阵 $I_3$，角速度增量取 $0$）；
       - 若关节属于 `CANONICAL_29DOF_JOINTS`，记录其在标准 29-DoF 中的精确索引 `0..28`。
     - 按树深度 `depth = 1..D_max` 预分组为张量索引表 `self.levels`（树的深度仅约 10 层，GPU 批量计算 4096 样本仅需 10 次矩阵乘加）。
   - `forward(root_pos, root_rot, q_29, root_lin_vel=None, root_ang_vel=None, qd_29=None)`：
     - 输入标准 29-DoF 顺序的 `q_29: (B, 29)`（若策略工作在 `dof_mode=23`，先用 `register_buffer` 缓存的 `default_joint_pos_29` 与 `active_indices_in_29` via `index_copy` 可微拼回 `(B, 29)`！）；
     - 输出所有跟踪关键刚体（`spec.key_body_names` + `pelvis`）的世界位置 `body_pos_w: (B, K, 3)`、旋转矩阵 `body_rot_w: (B, K, 3, 3)`、线速度 `body_lin_vel_w: (B, K, 3)` 与角速度 `body_ang_vel_w: (B, K, 3)`。

---

### 3.2 新增模块 2：`source/che_lab/che_lab/supermimic/wm_and_networks.py`
**职责**：定义 71D 纯本体状态空间、$SE(2)$ 局部世界模型、策略网络与双头价值网络。

1. **纯本体动力学状态向量 $s_t \in \mathbb{R}^{71}$（统一在标准 29-DoF 语义顺序下存储）**：
   $$s_t = \big[\underbrace{p_w}_{3},\; \underbrace{q_{wxyz}}_{4},\; \underbrace{q_{29}}_{29},\; \underbrace{v_w}_{3},\; \underbrace{\omega_w}_{3},\; \underbrace{\dot{q}_{29}}_{29}\big] \in \mathbb{R}^{71}$$
   - 注意：哪怕策略是 `23-DoF`，物理状态 $s_t$ 依然保留完整 `29-DoF`（冻结的 6 个手腕关节在真实仿真中也有微小的被动位置和速度），这样世界模型对不同 `dof_mode` 拥有完全统一的 71D 状态结构！

2. **$SE(2)$ 平移与偏航不变世界模型特征 $\phi(s_t) \in \mathbb{R}^{71}$**：
   令 $R_t = \text{quat\_to\_rotmat}(q_{wxyz})$，$H_t = \text{heading\_rotmat}(R_t)$（纯 Yaw 旋转矩阵），构造完全不依赖世界 $(x, y, \text{yaw})$ 的 71 维特征：
   - `root_z`: $p_{w,z}$ (`1D`)
   - `root_rot6d_h`: $\text{rot6d}(H_t^T R_t)$ (`6D`，仅编码俯仰与横滚倾角)
   - `q_rel_29`: $q_{29} - q_{0,29}$ (`29D`)
   - `lin_vel_h`: $H_t^T v_w$ (`3D`)
   - `ang_vel_b`: $R_t^T \omega_w$ (`3D`)
   - `qd_scaled_29`: $0.05 \cdot \dot{q}_{29}$ (`29D`)

3. **可微纯本体世界模型 `ProprioWorldModel`**：
   - 网络主干：输入 `concat([obs_rms(phi(s_t)), action_29_norm])`（`71 + 29 = 100` 维，其中 `action_29_norm` 为目标关节设定点相对 `q0_29` 的偏移 $(q_{\text{target},29} - q_{0,29}) / \text{scale}_{29}$），经过 3 层 `Linear(1024) + LayerNorm + SiLU`（CUDA 下开启 `bfloat16` autocast），最后一层零初始化输出归一化增量 $\tilde{\Delta}_t \in \mathbb{R}^{70}$，反归一化 $\Delta_t = \tilde{\Delta}_t \odot \sigma_{\Delta}$。
   - **半隐式四子步梯形积分 `integrate_state(s_t, delta_t, dt=0.02)`**（`SUBSTEP_DRIFT_W = 0.625`）：
     - $\Delta_t$ 拆分为：`[dp_h_res(3), dtheta_b_res(3), dq_res_29(29), dv_h(3), dw_b(3), dqd_29(29)]`（共 `70D`）；
     - 速度更新：
       $$v_{w, t+1} = v_{w,t} + H_t \, dv_h, \qquad \omega_{w, t+1} = \omega_{w,t} + R_t \, d\omega_b, \qquad \dot{q}_{t+1} = \dot{q}_t + d\dot{q}_{29}$$
     - 位置与姿态更新（以加权漂移速度 $v_{\text{drift}} = 0.375 v_t + 0.625 v_{t+1}$ 为基底叠加网络残差）：
       $$p_{w, t+1} = p_{w,t} + v_{\text{drift}} \Delta t + H_t \, dp_{h,\text{res}}$$
       $$R_{t+1} = R_t \, \exp\big((R_t^T \omega_{\text{drift}} \Delta t + d\theta_{b,\text{res}})^\wedge\big)$$
       $$q_{29, t+1} = q_{29, t} + \dot{q}_{\text{drift}} \Delta t + dq_{\text{res},29}$$
   - 同时提供精确逆运算 `compute_target_delta(s_t, s_{t+1}, dt=0.02) -> (B, 70)`，用于在真实回放数据上在线统计 `delta_rms` 并计算 Huber 回归损失。

4. **策略网络 `SuperMimicTrackerPolicy`（无缝兼容现有导出器）**：
   - 输入：`obs`（`10 + 4*D` 维，由 `obs_builder.build_obs_torch(..., mode="universal_tracker")` 直接可微生成！）。
   - 主干架构：内置可微 `RunningMeanStd(obs_dim)` + `MLP([512, 256, 128], activation=nn.ELU())` + 输出线性层 `Linear(128, D)`。
   - **上下肢残差前馈解耦（关键抗摔机制）**：
     - 从输入 `obs[:, 10 : 10 + D]` 直接切片取出 `q_ref_rel = q_ref_active - q0_active`；
     - 构造 `residual_mask`（腿部 12 个 `hip/knee/ankle` 关节为 `0.0`，腰部与手臂 `D - 12` 个关节为 `1.0`）；
     - 确定性动作均值：
       $$\mu(o_t) = f_{\text{MLP}}(\text{norm}(o_t)) + \text{mask} \odot \frac{q_{\text{ref\_rel}}}{\text{active\_action\_scale}}$$
     - **巨大工程优势**：
       1. 腰部与双臂直接获得参考姿态前馈，几百轮即可精准跟随侧身垂臂与下蹲收臂；腿部完全不受参考角死锁束缚，自由调节踝/膝力矩抵抗俯仰倾覆；
       2. 因为 `q_ref_rel` 本身就是 `obs[:, 10:10+D]` 的一部分，整个 `forward(obs) -> raw_action` 依然是一个**纯单输入 `obs` $\to$ 单输出 `actions` 的自包含 `nn.Module`**，`torch.jit.script` 与 `torch.onnx.export` 可一键整图导出，与 `run_mujoco_nav.py` 和 `x2_deploy_bridge.py` 100% 兼容！

5. **双头悲观/均值价值网络 `TwinSuperMimicCritic`**：
   - 输入：`concat([phi(s_t), ref_feat_t])`，包含 2 个独立 `MLP([512, 256, 128], LayerNorm, SiLU) -> Linear(1)`；
   - **值域硬截断（`value_clip`）**：前向输出强制 `clamp(0.0, V_max)`，其中 $V_{\max} = r_{\max} / (1 - \gamma)$（根治 32 步 BPTT 在长周期训练中追逐 Critic 虚高外推点导致的崩溃）。

---

### 3.3 新增模块 3：`source/che_lab/che_lab/supermimic/replay_and_trainer.py`
**职责**：多姿态参考动作库加载、GPU 序列回放池、可微跟踪奖励/软终止与 32 步 BPTT 训练器。

1. **多姿态 GPU 参考动作库 `MultiPostureMotionBank`**：
   - 直接加载 `CHE/data/motions/{g1|x2_ultra}/*.npz`（已由 `build_multiposture_motions.py` 烘焙好 50Hz `root_pos_w, root_quat_w, joint_pos, joint_vel, body_pos_w, body_quat_w, posture_id`）；
   - 支持**按 `posture_id`（直立 `0`、下蹲 `1`、侧身 `2`）等概率均衡采样初始帧（RSI: Reference State Initialization）**，确保深蹲和侧身蟹行获得与直立走完全相等的想象训练权重。

2. **可微全身跟踪奖励 $r_t$ 与多姿态安全软终止 $p_{\text{term}}$**：
   - 在每步想象状态 $\hat{s}_{t+1}$ 上调用 `DifferentiableMjTreeKinematics` 得到关键刚体位姿，在**当前参考帧的水平偏航系 $H_{\text{ref}}$**（或相对根局部系）下计算全可微奖励（每项乘以 $\Delta t = 0.02$）：
     - $r_{\text{joint}} = 1.2 \exp\big(-\|\hat{q}_{\text{act}} - q_{\text{ref,act}}\|^2 / (0.25 D)\big)$
     - $r_{\text{key\_pos}} = 1.2 \exp\big(-\frac{1}{K}\sum_{k=1}^K \|\hat{p}_{b,k} - p_{\text{ref},b,k}\|^2 / 0.04\big)$（局部关键刚体位置）
     - $r_{\text{height}} = 0.8 \exp\big(-(\hat{z}_{\text{root}} - z_{\text{ref}})^2 / 0.008\big)$（严格锁住 `0.52m` 深蹲与直立高度切换）
     - $r_{\text{vel}} = 0.8 \exp\big(-\|\hat{v}_{h,xy} - v_{\text{ref},h,xy}\|^2 / 0.20\big) + 0.5 \exp\big(-(\hat{\omega}_z - \omega_{\text{ref},z})^2 / 0.25\big)$
     - 正则惩罚：$-0.02 \|a_t - a_{t-1}\|^2 - 1.0 \sum \big(\text{ReLU}(\hat{q} - q_{\max}) + \text{ReLU}(q_{\min} - \hat{q})\big)^2$
   - **可微软终止概率 $p_{\text{term}}(\hat{s}_{t+1}) \in (0, 1)$（特别注意深蹲兼容性！）**：
     - 高度阈值 $z_{\min}$：G1 设为 **`0.34 m`**，灵犀 X2 设为 **`0.28 m`**（深蹲时 G1 骨盆约 `0.52 m`、X2 约 `0.43 m`，必须留足 `> 0.15 m` 余量，严禁把 `z_min` 设成 `0.50 m` 误杀深蹲！）；
     - 倾角阈值：投影重力 $g_{b,z} = R_{t+1, 2, 2}$（竖直向上为 $+1$，即 `projected_gravity_b[:, 2] = -R[:, 2, 2]`），深蹲时躯干前倾约 $40^\circ$（$\cos 40^\circ \approx 0.766$），故倾覆阈值设为 $R_{2,2} < 0.35$（约 $69^\circ$）：
       $$p_z = \sigma\!\left(\frac{z_{\min} - \hat{z}}{0.02}\right), \quad p_{\text{tilt}} = \sigma\!\left(\frac{0.35 - \hat{R}_{2,2}}{0.04}\right), \quad p_{\text{term}} = 1 - (1 - p_z)(1 - p_{\text{tilt}})$$

3. **32 步可微想象展开 BPTT 目标函数（支持 `torch.compile`）**：
   - 从 `GPUSequenceReplayBuffer` 采样 `B = 2048` 个真实存活状态（要求后续参考轨迹至少剩余 $H=32$ 帧）；
   - 循环 $h = 0 \dots H-1$（全部采用确定性策略输出 $a_h = \mu_\theta(o_h)$，维护存活权重 $W_0 = 1$）：
     - $\hat{s}_{h+1} = f_{\psi,\text{frozen}}(\hat{s}_h, a_h)$
     - 计算单步奖励 $r_h$ 与软终止 $p_{\text{term}, h}$，累加折扣期望回报：
       $$J_h = W_h \gamma^h \Big(r_h + \gamma \, p_{\text{term}, h} \cdot 0 + \text{尾步自举}(h = H-1)\Big), \qquad W_{h+1} = W_h (1 - p_{\text{term}, h})$$
     - 在最后一步 $h = H - 1$ 加上冻结双头 Critic 均值自举：$W_H \gamma^H \bar{V}_{\text{frozen}}(\hat{s}_H)$；
   - 策略损失 $L_\pi = -\frac{1}{B}\sum J$（注意：**不要**除以 $H=32$，或相应将梯度裁剪阈值设为 `clip_grad_norm_(1.0)`，避免本地 `allmimic` README 记录的“除以 $H$ 后梯度裁剪失效”陷阱！）。
   - **确定性部署防崩溃采样（`collect_det_frac = 0.25`）**：真实仿真环境采集时，前 `25%` 并行环境不加探索噪声（纯确定性动作运行），后 `75%` 环境加退火高斯探索噪声，确保世界模型始终见过确定性策略到达的真实状态流形。

---

### 3.4 新增脚本与微小挂载点

1. **新增服务器纯净训练入口 `scripts/train_supermimic_tracker.py`**：
   - **安全红线**：源码中**严禁**出现任何 `trainreg` 字符串、密码或个人密钥；服务器统一在外部命令行通过 `trainreg run -- python -u scripts/train_supermimic_tracker.py ...` 调用。
   - 复用现有的 `CHE-G1-AMP-Tracker-v0` / `CHE-X2-AMP-Tracker-v0`（以及新增注册 23-DoF 变体 `CHE-G1-23DoF-Tracker-v0` / `CHE-X2-23DoF-Tracker-v0`）作为底层 IsaacLab 物理采样器：
     - 在 [direct_nav_env.py](file:///D:/robot/rework/CHE/source/che_lab/che_lab/tasks/direct_nav_env.py) 中仅需补充一个轻量方法 `export_71d_robot_state() -> torch.Tensor`（拼接 `root_pos_w - env_origins`, `root_quat_w`, `joint_pos[:, canonical_joint_ids]`, `root_lin_vel_w`, `root_ang_vel_w`, `joint_vel[:, canonical_joint_ids]`）和支持 RSI（按参考动作帧重置机器人位姿与速度）的 `reset_to_reference_frames(env_ids, root_pose_7d, root_vel_6d, joint_pos_29, joint_vel_29)` 辅助接口！
   - 训练结束（及定期保存时）自动将 EMA 策略导出为：
     - `exported/policy_jit.pt`（TorchScript 单输入 `obs` $\to$ 单输出 `actions`，供 `run_mujoco_nav.py` 与 C++ 直接加载）；
     - `exported/policy.onnx`（若环境已装 `onnx`，opset 17，供灵犀 X2 `AimDK_X2` 加载）；
     - `exported/deploy_meta.json`。
2. **微调 [export_onnx.py](file:///D:/robot/rework/CHE/scripts/export_onnx.py)**：
   - 增加对 `SuperMimicTrackerPolicy` 检查点格式（含 `obs_rms` 归一化 buffer 与上肢残差掩码）的自动识别与一键离线导出支持（若无残差且为纯 ELU MLP 同时导出 `policy_mlp_numpy.npz`，含残差前馈时导出 `policy_jit.pt` 与 `policy.onnx`）。

---

## 四、验收标准与单元测试清单（编码智能体必须跑通）

新增本地零 IsaacLab 依赖的测试脚本 `tests/test_supermimic_tracker.py`，并在 Windows 本地使用 `& "D:\anaconda\envs\DRL_env\python.exe"` 实机验证以下 **7 项断言全部 `[PASS]`**，同时确保原有 `tests/test_che_full_pipeline.py` 的 **12 项测试继续 100% 通过**：

1. **`Test SM-01`（G1 与灵犀 X2 可微 FK 精度与梯度校验）**：随机采样 16 组根位姿、速度与 29/23-DoF 关节角，对比 `DifferentiableMjTreeKinematics` 与 MuJoCo 原生 `mj_forward` 计算的所有关键连杆世界位置与旋转矩阵，断言 `max_abs_err < 1e-5` 且反向传播梯度有限无 NaN。
2. **`Test SM-02`（71D 世界模型特征与积分的严格 $SE(2)$ 不变性）**：将同一机器人状态在世界水平面平移任意 $(\Delta x, \Delta y)$ 并旋转任意偏航角 $\Delta \psi$，断言 $\phi(s_t)$ 误差 `< 1e-5`，且 `integrate_state(s_t, compute_target_delta(s_t, s_{t+1}))` 往返重建 $s_{t+1}$ 误差 `< 1e-5`。
3. **`Test SM-03`（`ProprioWorldModel` 8 步自回归拟合收敛测试）**：在本地 `data/motions/g1/` 多姿态过渡片段上运行 30 步 `WorldModel` 更新，断言 8 步展开 Huber 损失单调显著下降（下降幅度 `> 50%`）。
4. **`Test SM-04`（深蹲 `0.52m` 与侧身姿态的奖励峰值及软终止防误杀校验）**：将 `crouch_walk_deep.npz`（G1 骨盆 `0.52m` / X2 `0.43m`，躯干前倾 $40^\circ$）代入可微奖励与软终止函数，断言与自身参考对比时单步奖励接近理论满分 `max_step_reward`，且软终止概率 `p_term < 0.01`（绝不误判为跌倒）。
5. **`Test SM-05`（32 步想象展开 BPTT 策略与双头 Critic 闭环梯度更新）**：在本地 CUDA GPU 上运行完整的 `SuperMimicTrackerTrainer` 单轮更新（WM + TwinCritic + 32 步 BPTT + EMA 更新），断言 Actor 全部参数收到非零有限梯度、上下肢残差掩码在腿部严格为 `0.0`、Critic 输出严格位于 `[0, V_max]`。
6. **`Test SM-06`（与 10Hz 扩散 `Generator` + MuJoCo 500Hz Sim-to-Sim 零修改联调验证）**：将 `SuperMimicTrackerPolicy` 导出为 `policy_jit.pt`，直接传入现有的 `run_mujoco_sim2sim_episode(robot_name="g1"|"x2", arch="generator_tracker", policy_ckpt=..., generator_ckpt=...)`，断言 G1 与灵犀 X2 均能零报错运行 500Hz 物理闭环！
7. **`Test SM-07`（源码安全纯净度与既有 12 项回归测试）**：扫描所有新增 `.py`/`.sh` 文件确认无任何 `trainreg` 钩子或个人训练密钥字符串，并串联运行 `tests/test_che_full_pipeline.py` 确认既有 12/12 测试全绿。

---

## 五、交付后的双端标准运行命令规范

编码智能体完成实现并通过上述 7+12 项本地测试后，在 `README.md` 中补充以下双端命令说明：

### 1. 本地单元测试验证（Windows 本地 PowerShell）
```powershell
& "D:\anaconda\envs\DRL_env\python.exe" "D:\robot\rework\CHE\tests\test_supermimic_tracker.py"
```
- **作用**：在本地 GPU/CPU 上无需启动 IsaacLab 即可完整验证双机型可微 FK、$SE(2)$ 世界模型、32 步 BPTT 更新及与 MuJoCo 500Hz `generator_tracker` 的闭环兼容性。
- **预期结果**：打印 `[PASS] Test SM-01` 至 `[PASS] Test SM-07`。

### 2. 服务器启动 SuperMimic 通用多姿态 Tracker 训练（Linux 服务器 SSH 终端 Bash）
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
- **作用**：在空闲 RTX 4090 上利用零断点编译的 32 步可微世界模型 BPTT 极速训练 G1 多姿态（直立+深蹲+侧身）50Hz 通用全身跟踪器（迁移灵犀 X2 时将 `--task` 换为 `CHE-X2-AMP-Tracker-v0`）。
- **关键参数**：`--compile` 开启世界模型多步损失与 32 步想象推演的 PyTorch 2.7 编译融合加速；`--max_iterations 3000` 为多姿态库推荐收敛轮数。
- **预期结果**：训练完成后在日志目录下自动导出 `exported/policy_jit.pt`，下载回本地即可配合 `outputs/ckpts/generator_g1_29dof.pt` 在 `run_mujoco_nav.py --arch generator_tracker` 中执行生成式多姿态避障闭环评测。
