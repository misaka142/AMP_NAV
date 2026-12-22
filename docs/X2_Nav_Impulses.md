# X2 端到端抗扰 PPO 实验

## 当前状态与约束

已在 Windows 本地实现扰动采样、训练奖励和统一评测。下列数字是[前一版单策略](X2_Nav_Balance.md)在 MuJoCo 的训练前基线。服务器 IsaacLab 启动、GPU 资源和 PPO 收益尚未验证。

策略仍用 GoalVisualStudent，输入为本体、目标、相对里程计和头部深度流，输出 29 维关节动作。模拟器在物理步之前施加世界坐标系的水平速度增量，单位为 m/s。方向、推力时刻、冲击次数、碰撞和稳定判据均不作为网络输入。没有姿态开关或受推后的外部控制器。

### 课程

`--push_profile default` 保留原来的动力学和单次推搡逻辑。新选项仅针对 `--end_to_end --nav_course beam` 的 PPO 和评估。可与 `--dynamics grip --sim2real field` 同用。显式场景替换默认推搡，保留质量、摩擦、刚度和阻尼随机化。MuJoCo 端不同时使用 `--push_velocity`。

| 参数 | 冲击类型 | 速度增量模长 |
|---|---|---|
| warmup | 温和侧推、侧推、斜推、连续冲击各占两条 | 侧推 0.18–0.36，斜推 0.20–0.35，连续两次各 0.15–0.25 |
| challenge | 同样配比，保留两条温和对照 | 温和侧推 0.18–0.36，其他同下三项 |
| lateral | 沿世界 y 轴，正负方向交替 | 0.45–0.67 |
| diagonal | 向前并向左或向右，夹角 0.35–0.80 rad | 0.40–0.56 |
| repeat | 先侧推，间隔 18–36 步后斜推 | 两次各 0.25–0.42 |

每 8 个相邻种子形成一组，训练时按环境独立的回合序号轮换方向和重新采样。第一次触发要求骨盆连续 12–32 步不高于 0.51 m。第二次间隔 0.36–0.72 s，独立于当时姿态和稳定程度。若机器人提前跌倒或错过触发，不计严格成功。

- 训练保留 AMP 与导航任务奖励。每次冲击后的第一秒内，每个越出稳定窗口的控制步额外扣 0.10。全部冲击触发后，距最后一次至少 1 s、连续稳定 15 步且目标距离缩短至少 0.20 m，额外奖励 2 分，每回合最多一次。
- 训练日志 `training.csv` 新增 `impulses`、`second_hits`、`recovered_finishes`，分别记录该批次实际冲击次数、第二次冲击数、获得恢复奖励并完成的回合数。它们用于排错，不能代替闭环验收。
- 独立评估重新从每个环境的第 0 个冲击计划开始。查看 `student_episodes.csv` 或 MuJoCo 的 `episodes.csv` 中的 `push_ticks`、`push_count` 和 `expected_pushes`。每次新冲击清空上一段恢复记录。`recovery_s`、`rebalanced_at_s`、`recovery_progress_s` 和 `unstable_ticks_1s` 只描述最后一次冲击。严格判定看 `post_push_success`，要求冲击全部发生、末次后恢复稳定推进、未跌倒未碰撞、完成过梁并在 20 s 内直立停稳 3 s。首次触发时间、关节与深度输入仍由各仿真器实际轨迹决定。

## MuJoCo 训练前基线

模型为 `outputs/x2_nav_gtrxl/balance/release/x2_nav.onnx`，SHA-256 为 `1563cf3952d1223090987b4585bf0399a5cfd592eba07f636d1ac8a582bbb930`。统一记录在 `outputs/x2_nav_gtrxl/impulses/baseline.csv`。基线包含 37 回合、47 次实际冲击，逐回合核对了 `episode.csv` 的施加步和摘要。仅用于同组对照，专项组和混合组不应合并成可靠性估计。

| 组别 | 起始种子 | 严格完成 | 条件 |
|---|---:|---:|---|
| warmup | 83520 | 8/8 | grip + field |
| challenge | 83520 | 4/8 | grip + field |
| lateral | 86480 | 0/6 | grip + field |
| diagonal | 86480 | 1/6 | grip + field |
| repeat | 86480 | 1/6 | grip + field |
| 原回归组 default | 3194 | 3/3 | 仅 grip |

混合强扰动组的成功来自两条温和侧推和两条双冲击。应分别观察左右、斜推、双冲击和原回归组。固定种子留给评估，训练使用不同种子。

## Windows 本地 PowerShell · 同步与传输

由项目成员执行[完整 Git 同步清单](X2_Nav_EndToEnd.md#由项目成员手动同步)，包含本次新增的测试、实验文档及未提交的前置依赖。先核对暂存区，再提交和推送。模型、数据和日志留在 Git 之外。

恢复组内网络后，将已验收的初始学生传至服务器个人目录。先查看本地哈希，预期 SHA-256 为 `712b51d9bbb8816a9e1d4f0d6a1551ea5463f5b90021fb75ba6a4e9ce8e17a43`。下面用新文件名避免混淆历史模型。已有同名文件时先核对哈希，避免覆盖。

```powershell
Set-Location D:\robot\rework\CHE
$student = 'outputs/x2_nav_gtrxl/balance/release/student.pt'
Get-FileHash -Algorithm SHA256 $student
$server = Read-Host '组内 SSH 目标，格式为用户名@主机'
scp $student "${server}:YXM/CHE/outputs/x2_balance_712b51d9.pt"
```

## Linux 组内 GPU 服务器 SSH 终端（Bash）

### 1. 查询与同步

先在实际的 CHE 项目目录中核对 Git 分支和版本。仅快进拉取后，确认训练入口含有 `--push_profile`，再进入 tmux。若未找到该参数，请检查本地改动是否已推送。下列代码不启动训练。

```bash
cd "$HOME/YXM/CHE" || exit 1
git status -sb
git pull --ff-only origin main
git rev-parse --short HEAD
grep -n -- '--push_profile' scripts/train_amp.py
df -h .
nvidia-smi
tmux new -s x2-impacts
```

### 2. 在 tmux 中检查模型、数据和环境

复用原有 yxm_fusion，直接引用仓库的三个 Python 源码目录。检查期望为 38 个 V4 文件、两个快照哈希都匹配。若找不到 `trainreg`，先向组内管理员确认登记入口。查询时只输入公开 Name ID，检查待结算资源点，确认 `eligibility` 为 `eligible` 且 `balancePoints` 为正。只选择空闲 GPU，仿真与训练使用同一设备。下面的 Bash 数组在当前 tmux 终端复用。

```bash
cd "$HOME/YXM/CHE" || exit 1
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate yxm_fusion
export PYTHONPATH="$PWD/scripts:$PWD/source/che_lab:$PWD/source/rsl_rl_amp:$PWD/source/beyondAMP:${PYTHONPATH:-}"
export LD_PRELOAD="$CONDA_PREFIX/lib/libstdc++.so.6"
export LD_LIBRARY_PATH="$HOME/miniconda3/pkgs/libglu-9.0.3-h5888daf_1/lib:${LD_LIBRARY_PATH:-}"
student="$PWD/outputs/x2_balance_712b51d9.pt"
amp="$PWD/outputs/logs/che_x2_posture_v2_29dof/2026-12-21_12-11-47/model_2500.pt"
if [[ ! -f "$amp" ]]; then amp="$PWD/outputs/x2_posture_v2_2500/model_2500.pt"; fi
command -v python trainreg
read -r -p '公开 Name ID ' account
trainreg balance --name-id "$account" --json
find data/motions/x2_ultra_v4 -maxdepth 1 -name '*.npz' | wc -l
printf '%s  %s\n' 712b51d9bbb8816a9e1d4f0d6a1551ea5463f5b90021fb75ba6a4e9ce8e17a43 "$student" ca187aa7ced19f7354679383c9ce1acbd25e5b7a41730254a7337f292aee7cc1 "$amp" | sha256sum -c -
nvidia-smi
read -r -p '空闲 GPU 编号 ' gpu
common=(--task CHE-X2-Nav-GTrXL-v0 --end_to_end --nav_course beam --dynamics grip --sim2real field --device "cuda:$gpu" --rldevice "cuda:$gpu" --enable_cameras --headless)
```

### 3. 短程验证与分阶段训练

以下为尚待服务器验证的启动方案。每次新启动或重启前，都要重新执行第 2 步中的资源查询并核实 GPU。每次仅运行一条训练命令。按 trainreg v1.3 在自己的远程终端隐藏输入密钥，登记后核对任务并由本人确认启动。不要在命令、配置或聊天中填写密钥。仅登记成功不代表已开始训练，须看到实际迭代日志。tmux 可用 Ctrl+B 再 D 分离，用 `tmux attach -t x2-impacts` 恢复。

先以 8 个环境做 8 次迭代，每轮 50 个控制步。末尾自动执行闭环评估。检查 `outputs/logs/che_x2_nav_e2e/<时间戳>/` 内的 `navigation.json`、`training.csv`、`student_episodes.csv` 和 `ppo_8.pt`。确认有真实冲击、第二次触发、有效相机覆盖与有限损失，检查失败类型。若动作映射、碰撞、相机、扰动或训练数值异常，先排查，不要直接扩大训练。

```bash
trainreg run -- python scripts/train_amp.py "${common[@]}" --nav_stage ppo --resume_ckpt "$student" --teacher_ckpt "$amp" --push_profile warmup --num_envs 8 --seed 51600 --max_iterations 8
```

短程验证正常后，从原始学生开始预热。下列 40 轮是小批实验规模，先检查闭环结果与回归组。资源准入不代表余额足以跑完。

```bash
trainreg run -- python scripts/train_amp.py "${common[@]}" --nav_stage ppo --resume_ckpt "$student" --teacher_ckpt "$amp" --push_profile warmup --num_envs 16 --seed 51608 --max_iterations 40
```

切换到混合强扰动时，加载预热后的完整 PPO 文件，恢复优化器、AMP 判别器和探索方差。额外 80 轮结束时，若从第 40 轮续训，预期文件为 `ppo_120.pt`。环境状态与随机序列重新初始化。

```bash
read -r -p '通过预热检查的 ppo_40.pt 绝对路径 ' warm
trainreg run -- python scripts/train_amp.py "${common[@]}" --nav_stage ppo --resume_ckpt "$warm" --teacher_ckpt "$amp" --push_profile challenge --num_envs 16 --seed 51624 --max_iterations 80
```

单独验收时用不同于训练的种子，保持与本地评测组相同的环境数和冲击计划。先后对初始权重和新检查点使用相同参数。IsaacLab 与 MuJoCo 的接触、相机和执行器实现有差异，不能假定两边成绩相同。

```bash
read -r -p '需要验收的 student.pt 或 ppo_120.pt 绝对路径 ' candidate
trainreg run -- python scripts/train_amp.py "${common[@]}" --nav_stage eval --resume_ckpt "$candidate" --push_profile challenge --num_envs 8 --seed 83520
```

## Windows 本地 PowerShell · 下载与同条件复测

将服务器检查点保存到新目录。下面的 `$server` 沿用上面的 SSH 目标。复核新模型时先导出 ONNX，再分别运行六组。仅重放基线时跳过下载和导出，把 `$model` 改为 `outputs/x2_nav_gtrxl/balance/release/x2_nav.onnx`，仍使用独立输出目录。

```powershell
Set-Location D:\robot\rework\CHE
$py = 'D:\anaconda\envs\DRL_env\python.exe'
$env:PYTHONPATH = '.;source/che_lab;source/beyondAMP;source/rsl_rl_amp;outputs/x2_nav_gtrxl/transfer/onnxlib'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$out = "outputs/x2_nav_gtrxl/impulses/recheck_$(Get-Date -Format yyyyMMdd_HHmmss)"
New-Item -ItemType Directory -Path $out | Out-Null
$checkpoint = Read-Host '服务器 PPO 文件绝对路径'
scp "${server}:$checkpoint" "$out/student.pt"
& $py scripts/export_x2_nav.py --student "$out/student.pt" --output $out
$model = "$out/x2_nav.onnx"
```

下列命令将每组写入独立目录。任一回合未满足严格判据时，该组返回非零。若未生成完整的 `episodes.csv`，先检查运行错误。比较同组的跌倒、碰撞、超时和完整恢复，尤其要确认 `repeat` 每回合两次冲击。同步复测[方向与视觉回归](X2_Nav_EndToEnd.md#复测现有权重)后再考虑替换已验收权重。

```powershell
$runner = 'scripts/sim2sim/run_x2_nav.py'
$beam = @('--student', $model, '--end_to_end', '--course', 'beam', '--dynamics', 'grip', '--require_push')
foreach ($profile in 'warmup','challenge','lateral','diagonal','repeat') {
    $mixed = $profile -in @('warmup','challenge')
    $seed = if ($mixed) { 83520 } else { 86480 }
    $n = if ($mixed) { 8 } else { 6 }
    & $py $runner @beam --sim2real field --push_profile $profile --seed $seed --trials $n --output "$out/$profile"
}
& $py $runner @beam --seed 3194 --trials 3 --output "$out/legacy"
```
