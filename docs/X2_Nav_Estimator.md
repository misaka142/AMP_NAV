# X2 平地腿式里程计与非对称抗扰 PPO

## 输入约定

适用于 29 关节 GoalVisualStudent。以起步骨盆水平朝向为 x 轴，输入任务给出的二维终点。每 20 ms 提供按训练关节名排列的绝对角度、速度、骨盆坐标系陀螺仪和重力单位向量，以及上一拍限幅后的归一化动作。每 100 ms 提供标定到训练内参的 64×40 轴向深度（米）和采集时刻。图像补边和有效掩码沿用原接口。动作历史在执行器模拟延迟之前采集。

[SensorState](../source/che_lab/che_lab/core/x2_estimator.py) 用髋膝踝正向运动学与足底接触球估计骨盆高度，在上、下两次采样间按接近地面的程度加权足底点的反向位移。陀螺仪经姿态补偿后积分相对航向。前进方向的位移残差用两个系数拟合，从站立到下蹲连续插值。机器人位置、仿真接触、碰撞、推力事件、障碍物和标注姿态均不输入估计器。

系数标定使用旧 PPO 第 120 轮在 MuJoCo 的三个独立诊断回合（63640–63642，温和扰动）。每 20 步采样一次累计水平位移误差，两个回归项为沿航向的位移向量分别乘以 1−c 和 c 后的累计量，c 为 (0.64−估计高度)/0.16 截断到 [0,1]。岭回归正则项为 0.05，得 0.0601、0.2248。只有拟合标签和评分环节使用仿真位移。该近似假设平地上至少一只脚支撑，跳跃、滑移、长时间漂移、足底形变和坡道可能导致误差增大。

[SensorPackets](../deploy/agibot_x2/x2_sensor_policy.py) 在 CPU 上将实际传感器读数打包为状态、图像和采集时间，配合 ONNX 的 reset 和历史缓存使用。每次启动重建实例并清空网络记忆。需要在外部完成时钟同步、关节排序、IMU 坐标变换、头部角度和相机标定。该接口不发送电机命令。未在真机上验证，原有点云控制桥不能直接执行这份策略。

## 训练

Linux 服务器 Bash 在现有 X2 端到端 PPO 参数基础上附加 `--estimated_state --truth_steps 20 --nav_save_interval 25`。数值是可调整的实验配置。全量指令沿用[抗扰实验](X2_Nav_Impulses.md)的任务、相机、权重和环境参数，按所在服务器的使用规则启动。使用与评测分开的训练种子。

- 训练前 20 轮将高度、相对目标、里程计和航向的真值混合权重从 1 线性降至 0，随机测量噪声幅度由 50% 增至 100%。固定标定误差、丢帧、空洞和物理延迟保持开启。第 21 轮开始之前重置环境与网络记忆。设置 `--truth_steps 0` 可从第一轮起关闭引导。
- Critic 在原价值基线上学习一个残差，专用输入为仿真机身线速度、角速度、高度和相对目标。只在训练阶段用于价值、引导值与优势估计。Actor 部署模型不含该残差网络。PPO 检查点单独保存残差参数、优化器和课程计数。
- 同一课程断点续训应沿用原 `--truth_steps`，可显式指定 0 以提前关闭。检查 `truth_weight`、`measurement_gain` 和 `estimator_iteration`。独立闭环评估始终使用估计值和完整扰动。导出的 ONNX 需要外部传感器前处理。
- 默认每个环境每轮采集 50 步。若在共享 GPU 上显存不足，应降低并行数。使用 `--nav_save_interval` 指定保存间隔，完成写入后再原子替换最终 .pt 文件。

## Windows 本地 PowerShell 验证

在项目根目录使用现有 DRL_env 及[抗扰实验](X2_Nav_Impulses.md)中的 PYTHONPATH。下面的命令检查原始学生搭配估计器的强扰动闭环，写入单独目录。新检查点可换成导出后的 ONNX 路径。评测按 500 Hz 物理、50 Hz 控制执行。只要有回合未通过，程序就会以非零状态退出，需核对 episodes.csv 是否包含全部回合。

```powershell
$py = 'D:\anaconda\envs\DRL_env\python.exe'
$model = 'outputs/x2_nav_gtrxl/balance/release/x2_nav.onnx'
$out = "outputs/x2_nav_gtrxl/impulses/check_$(Get-Date -Format yyyyMMdd_HHmmss)"
& $py scripts/sim2sim/run_x2_nav.py --student $model --estimated_state --end_to_end --course beam --dynamics grip --sim2real field --push_profile challenge --require_push --seed 87680 --trials 8 --output $out
```

统计严格完成列 post_push_success，要求全部计划冲击触发，末次冲击后恢复推进、过梁并在终点站稳。height_mae_m 和 odom_final_m 分别是单回合高度平均绝对误差及终点水平定位误差。训练前原学生 87680 起始种子 warmup 6/8、challenge 5/8，86480 起始种子 lateral 0/6、diagonal 1/6、repeat 1/6。另有 83520 起始种子两组用于选初始权重，分别为 8/8 和 5/8。上述为模拟传感器闭环结果，不代表实测硬件性能。
