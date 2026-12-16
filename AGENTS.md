# `CHE` 人形机器人多姿态自主避障导航项目工作流与服务器规范

> 本工程面向 Unitree G1 与智元灵犀 X2 的多姿态（直立、侧身过窄缝、下蹲过矮梁）自主避障导航任务，基于 `beyondAMP` + `IsaacLab v2.3.0` 构建，支持分层规划、条件化多姿态 AMP 单策略、以及 10Hz 条件生成式 Generator + 50Hz 全身 Tracker 架构。

## 一、研发与训练工作流

严格采用 **“本地 Windows 编写与单测 → 推送 GitHub → 组内 Linux GPU 服务器拉取并经 `trainreg` 登记训练 → `scp` 下载权重回本地 Windows MuJoCo 验证 → 灵犀 X2 真机部署”** 工作流：

1. **本地 Windows（开发、数据生成与 MuJoCo Sim-to-Sim 验收）**：
   - 使用既有 `D:\anaconda\envs\DRL_env\python.exe` 执行数据清洗、单元测试与 MuJoCo 500Hz 异构闭环避障验证。
   - 保护本机既有 Conda 环境，未经确认不得执行覆盖核心包版本的 `pip install` 或降级操作。
   - `descriptions/`、`data/`、`outputs/`、`logs/` 等大型资产已在 `.gitignore` 中排除，不提交至 GitHub。
2. **组内 Linux GPU 服务器（IsaacLab 并行强化学习与扩散模型训练）**：
   - 复用已实机验证的独立 Conda 环境 `yxm_fusion`（`Isaac Sim 5.1.0` + `IsaacLab v2.3.0` + `torch==2.7.0+cu128` + `diffusers==0.43.0` + `mujoco==4.1.0`）。
   - 首次部署仅需对本项目 3 个轻量纯 Python 子包执行无依赖可编辑挂载（`pip install --no-deps -e source/beyondAMP -e source/rsl_rl_amp -e source/che_lab`），绝对不改动环境内既有核心依赖版本。
3. **训练登记与安全红线**：
   - **严禁**在任何代码、文档、配置文件、命令行参数、环境变量或日志中写入服务器密码或个人训练密钥（`Personal training key`）。
   - 保持所有 `.py` 训练脚本源码纯净（不硬编码 `trainreg` 钩子或个人标识）。
   - 服务器启动训练统一在 `tmux` 会话内使用 `trainreg run -- python scripts/train_amp.py ...` 启动，保持 `trainreg` 为训练进程直接父进程（不使用 `&`、`nohup`、`setsid`）。
4. **GitHub 远程仓库与代码同步约定**：
   - 本项目对应公开 GitHub 仓库：`https://github.com/misaka142/AMP_NAV`。
   - **今后每次本地代码修改完成后，仅向用户提供对应的 Git 同步命令（`git add` / `git commit` / `git push` 及服务器 `git pull`），所有 Git 同步命令均由用户本人执行，严禁编码智能体未经明确授权代为执行远程同步。**
5. **验证准则**：
   - 未经实际运行验证，不宣称代码或配置可直接用于长周期训练或真机部署。
   - 操作命令须明确区分 **Windows 本地 PowerShell** 与 **Linux 服务器 SSH 终端（Bash）**，并附带作用、关键参数含义与预期结果。
