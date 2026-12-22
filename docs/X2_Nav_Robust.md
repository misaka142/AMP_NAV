# X2 Ultra 多场景通行与迁移扰动

沿用 `CHE-X2-Nav-GTrXL-v0`。训练使用 `6e9d770` 的 `mixed` 课程，在固定走廊 `ppo_40.pt` 上迁移，32 个并行环境、种子 43，跑完 54 轮 PPO。评测与导出使用 `3b8afe9` 和同一份 `ppo_54.pt`。训练后调整了门中心估计、失去深度后的踝关节反馈和 MuJoCo 长路线的可见地面。直接用最新版重训会从第 1 轮应用这些控制修正。

## 场景与判分

- `B` 表示矮梁，`D` 表示门，`P` 表示立柱。每 6 条覆盖 3 类障碍的 6 种次序，每隔 6 条增加一根末端立柱，包含连续绕柱。随机化起始方向、终点横向位置、障碍间距、梁高、柱偏移和门中心。每个环境的布局和标定随种子确定，回合内测量噪声持续更新。
- 混合场景门宽固定 56 cm，门中心相对目标线最多偏移 11 cm。原固定走廊 `corridor` 仍为 44 cm 居中窄门。两组分开评估。仅覆盖平地、静态障碍和向前推进的路线。
- 学生从深度图和本体观测估计障碍，保留原 GTrXL 记忆与步态。斜视横梁时检查图像下部是否有支撑，转身侧移后冻结门心估计，绕柱后用相对目标线的横向误差回正。策略包含显式几何判别与姿态控制，未向策略提供障碍真值或路线顺序。
- 每个障碍有两个物理检查点，依次检查进入与完全通过。过梁后需重新站起，过门需侧身并在出门后回正。68 秒内完成全部检查点，在目标 28 cm 内直立停稳 3 秒。10 步均值速度不超过 0.05 m/s，平均绝对偏航角速度不超过 0.10 rad/s。碰撞、跌倒、过早回正或超时均失败。Isaac Sim 的 `accepted` 另要求平均滑移低于 0.25、峰速低于 1.2 m/s、相机覆盖率高于 90%。

## 传感器和执行器

50 Hz 控制，10 Hz 深度，64 × 40 轴向深度图附有效掩码。配置在 `source/che_lab/che_lab/core/x2_transfer.py`。下表是用于压力测试的假设，尚未根据实机数据标定。

| 扰动 | field 常规 | stress 加强 |
|---|---:|---:|
| 固定到达延迟 | 40 ms | 60 ms |
| 整帧丢失 / 像素空洞 | 6% / 3.5% | 14% / 8% |
| 深度增益偏差上限 | 0.5% | 1.25% |
| 深度标准差，z 以米计 | 0.003 + 0.0015 z² m | 常规的 2.5 倍 |
| 角速度 / 投影重力标准差 | 0.008 rad/s / 0.0015 | 常规的 2.5 倍 |
| 高度 / 关节位置 / 关节速度标准差 | 1 mm / 0.001 rad / 0.03 rad/s | 常规的 2.5 倍 |
| 里程尺度 / 横向漂移 / 航向偏差上限 | 0.2% / 0.65 mm 每米 / 0.003 rad | 常规的 2.5 倍 |
| 位置指令增益偏差 / 上一步指令占比 | ±0.6% / 4%–9% | ±1.5% / 10%–22.5% |
| 仅 MuJoCo 的滑动摩擦 / 力矩倍率 | 0.88–1.12 / 0.975–1.025 | 0.70–1.30 / 0.9375–1.0625 |

`off` 关闭新增扰动。Isaac Sim 保留原相机丢帧和空洞，MuJoCo 加 `--noise` 可启用原相机噪声。两端分别采样逐帧噪声，跨引擎比较相同布局，不能假定每个像素完全相同。未接收到首帧或帧龄超过 450 ms 时切换到站立反馈。该行为仅在仿真中验证，不能当作硬件急停。

## 本次评测

每个数均按首回合成功数 / 总数统计。旧模型是固定走廊的 `ppo_40.pt`。在同一引擎内对比相同种子、相同路线和相同扰动档位。比较包括策略代码和权重的共同变化，无法单独归因于 PPO。50 条组使用训练外种子，并在开发过程中重复运行过。

| 环境和条件 | 种子 | 旧模型 | 本次 | 本次结果说明 |
|---|---:|---:|---:|---|
| Isaac Sim，field | 20280201 | 7/20 | 20/20 | 20 次满足 accepted |
| Isaac Sim，field | 20280301 | 11/50 | 50/50 | 50 次满足 accepted |
| Isaac Sim，stress | 20280201 | 未测 | 17/20 | 16 次满足 accepted，3 次超时，1 次成功但峰速过高 |
| MuJoCo，无新增噪声且关闭原相机噪声 | 20280201 | 未测 | 20/20 | 保留原 20 ms 传输延迟 |
| MuJoCo，field | 20280201 | 8/20 | 19/20 | 1 次跌倒 |
| MuJoCo，field | 20280301 | 14/50 | 44/50 | 6 次跌倒 |
| MuJoCo，stress | 20280201 | 6/20 | 13/20 | 7 次跌倒 |
| 原 44 cm 走廊，相机原噪声 | 20270201 | 未纳入本次对照 | 两端各 20/20 | 仅测试居中门 |

**失效定位。** MuJoCo 常规组的 7 次跌倒均在过梁期间，滑动摩擦倍率在 1.088 至 1.115 之间。在同一个 ONNX 上，仅对失败路线把 `run_x2_nav.py` 中的 `friction` 固定为 1.0，保留原始随机数采样、力矩倍率与全部感知噪声。常规组 7/7、强扰动组 4/7 恢复成功。该诊断在单独的本地副本运行，正式结果保留全部失败。建议下一轮优先覆盖高摩擦蹲行时的前倾与恢复动作，并换新种子重新验收。

**深度断流。** MuJoCo 在种子 101 的前四条路线上测试了从启动无深度和 0.8 秒后全断流两种条件。共 8 个回合均坚持 68 秒，无碰撞、无摔倒，全部记录为超时。从启动无深度时最大位移 10.8 cm。尚未覆盖门内、梁下等位置的突然断流，也未接入实机传感器。

**导出。** 原始批量 20 中录制环境 6 的 2,263 步，另加 232 步合成输入。CPU PyTorch 与 ONNX 的最大动作绝对差为 1.45 × 10⁻⁵ 以内。CUDA FP32 与 CPU 的差为 2.37 × 10⁻⁵ 以内，CUDA TF32 重放与原记录的差为 0.000953 以内。原记录直接与 CPU 比较的最大差为 0.01279，不能将同精度一致性解释为跨精度逐位相同。模型、视频、日志与大文件均留在忽略目录。

## Linux 服务器 SSH 终端（Bash）

在项目目录的 tmux 会话中复用已有环境、机器人资产、V4 动作库和 Posture-v2 教师。先确认提交版本和空闲显卡。登记前缀适用于需登记的服务器。本次在用户指定的免登记机器运行，使用空前缀 `prefix=()`。

```bash
cd "$HOME/YXM/CHE" || exit 1
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate yxm_fusion
git status -sb
nvidia-smi
read -r -p '可用 GPU 编号 ' gpu
prefix=(trainreg run --)
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH="$PWD/scripts:${PYTHONPATH:-}"
export LD_PRELOAD="$CONDA_PREFIX/lib/libstdc++.so.6"
export LD_LIBRARY_PATH="$HOME/miniconda3/pkgs/libglu-9.0.3-h5888daf_1/lib:${LD_LIBRARY_PATH:-}"
common=(--task CHE-X2-Nav-GTrXL-v0 --device "cuda:$gpu" --rldevice "cuda:$gpu" --headless --enable_cameras --nav_video --kit_args="--/renderer/multiGpu/enabled=false --/plugins/carb.tasking.plugin/threadCount=6")
```

在本次获授权的免登记机器，执行下一段后再运行后续命令。

```bash
prefix=()
```

迁移训练从上一阶段 40 轮检查点开始。输出目录在 `[nav]` 行，保留 `training.csv`、`navigation.json` 和 `ppo_54.pt`。只复验时可跳过训练。

```bash
read -r -p '走廊 ppo_40.pt 路径 ' parent
"${prefix[@]}" python -u scripts/train_amp.py "${common[@]}" --nav_course mixed --sim2real field --nav_stage ppo --resume_ckpt "$parent" --num_envs 32 --max_iterations 54 --seed 43
```

四次独立运行分别检查常规组、留出组、强扰动和旧窄门。保留种子与环境数的组合。`--nav_video_env` 选择录制环境，所有环境首回合仍写入 `student_episodes.csv`。旧模型对照将前两条命令中的检查点换回 `ppo_40.pt`。

```bash
read -r -p '混合课程 ppo_54.pt 路径 ' student
evaluate=(--nav_stage eval --resume_ckpt "$student" --max_iterations 1)
"${prefix[@]}" python -u scripts/train_amp.py "${common[@]}" "${evaluate[@]}" --nav_course mixed --sim2real field --seed 20280201 --num_envs 20 --nav_video_env 6
"${prefix[@]}" python -u scripts/train_amp.py "${common[@]}" "${evaluate[@]}" --nav_course mixed --sim2real field --seed 20280301 --num_envs 50 --nav_video_env 9
"${prefix[@]}" python -u scripts/train_amp.py "${common[@]}" "${evaluate[@]}" --nav_course mixed --sim2real stress --seed 20280201 --num_envs 20 --nav_video_env 10
"${prefix[@]}" python -u scripts/train_amp.py "${common[@]}" "${evaluate[@]}" --nav_course corridor --seed 20270201 --num_envs 20 --nav_video_env 18
```

以常规组的原批量回放 TF32 与 FP32。将生成的 `cuda_replay.pt`、同目录的 `student_trace.pt` 和训练检查点一起下载。

```bash
read -r -p '常规 20 条评测目录 ' trace
"${prefix[@]}" python scripts/export_x2_nav.py --student "$student" --trace "$trace/student_trace.pt" --cuda_replay "cuda:$gpu" --batch 20 --output "$trace"
```

## Windows 本地 PowerShell

在 CHE 根目录复用 DRL_env。本机 ONNX 依赖保存在忽略目录。运行 40 项导航测试，随后使用服务器轨迹导出并校验模型。保留同名 JSON，其中记录关节顺序、记忆输入、精度对照和摘要值。

```powershell
$python = 'D:\anaconda\envs\DRL_env\python.exe'
$env:PYTHONPATH = 'source/che_lab;source/beyondAMP;source/rsl_rl_amp;outputs/x2_nav_gtrxl/transfer/onnxlib'
& $python -m pytest -q tests/test_x2_transfer.py tests/test_x2_corridor.py tests/test_x2_door.py tests/test_x2_beam.py tests/test_x2_course.py tests/test_x2_nav.py
$student = Read-Host '本地 ppo_54.pt 路径'
$trace = Read-Host '轨迹和 CUDA 回放所在目录'
$out = 'outputs/x2_nav_gtrxl/robust_recheck'
& $python scripts/export_x2_nav.py --student $student --trace "$trace/student_trace.pt" --reference "$trace/cuda_replay.pt" --output "$out/export"
```

用相同 ONNX 和 500 Hz 物理仿真复测。每组保留 `episodes.csv`、每回合状态、姿态、原始和送达深度。任意路线未成功时脚本返回 1。断流组预期超时，另查跌倒、碰撞和漂移。未加噪声对照去掉常规组的 `--noise --sim2real field`。

```powershell
$model = "$out/export/x2_nav.onnx"
$runner = 'scripts/sim2sim/run_x2_nav.py'
& $python $runner --student $model --course mixed --noise --sim2real field --seed 20280201 --trials 20 --output "$out/standard"
& $python $runner --student $model --course mixed --noise --sim2real field --seed 20280301 --trials 50 --output "$out/holdout"
& $python $runner --student $model --course mixed --noise --sim2real stress --seed 20280201 --trials 20 --output "$out/stress"
& $python $runner --student $model --course corridor --noise --seed 20270201 --trials 20 --output "$out/corridor"
& $python $runner --student $model --course mixed --noise --sim2real field --seed 101 --trials 4 --blind --output "$out/blind"
& $python $runner --student $model --course mixed --noise --sim2real field --seed 101 --trials 4 --blackout 0.8 --output "$out/blackout"
```
