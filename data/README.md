# 训练数据与评测记录

## 课程绕障任务

`configs/acceptance.json` 定义划分与容差。`configs/experiment_plan.md` 规定共用语义，`configs/network_plan.md` 说明本次神经对照。`src/prepare_demonstrations.py` 造题、生成示范，`mini_pi/route_checker.py` 独立检查。参考求解器只用于制备标签和评测。

| 文件 | 字段及含义 |
|---|---|
| manifest.jsonl | id 是题号，group 为 10000p 取整，同一 p 的三种预算留在同一 split。p、budget 为两项公开数值，图像和绕障指令可从公开题面构造 |
| freeze.json | 共用协议、配置、划分的摘要。改动后重新造题并训练，禁止混合版本 |
| train_17.jsonl、train_43.jsonl、train_89.jsonl | 每行含 id、同题示范号 trace、steps 和 answer。每套 80 个母题 × 3 个预算 × 12 次示范 |
| repair_manifest.jsonl | 旧版数值基线的额外几何集合，不参与本次神经模型训练 |

每一步包括技能 op、有符号纵坐标 y、读出 result 和布尔停止位 stop。读出为 [y, |y|]。横坐标由技能决定。answer 是真实折线长度。神经 A/C 用 z=atanh(4(h−1)) 训练，导出为原单位。B 将高度和长度表示为整数，读出时除以 200。内部 Chain 接口对连续动作再按 1.25 缩放，持久化 JSONL 的纵坐标已经还原。

`outputs/net_test_C_17.jsonl` 示例 g11446-0 的 draw=1 对应采样种子 1123476，首航点 y≈0.975651。按 id、draw、training、setting、seed 对齐 `results/net_test_C_17.jsonl` 的逐项分数。原始行另含 split、freeze、weights、elapsed_ns、calls、prediction、exception。elapsed_ns 是批量耗时均摊，calls 统计速度场求值。评分行给出 parsed、answer_ok、chain_ok、joint、first_error、error、gap 等。失败或缺失保留在预定分母内。验证与测试合计 20,736 条。没有 net_ 前缀的旧版几何数据与结果另见旧版说明。

## 原生 Reacher 数据

`reacher/manifest.json` 每条记录有回合 id、初态 group、集合 split、指令 instruction、末端距离达标标记 success 及技能段 segments。原始采集标记只查距离，闭环联合成功另查肘部方向。初态 8400 至 8447 各生成 elbow+ 和 elbow− 两个解，存储时负方向用 ASCII 减号。用 1701 打散初态，32/8/8 个初态对应 64/16/16 条轨迹。仿真对照另用 9200 至 9215。

每个同名 NPZ 对应一个回合，读取可用 `np.load(path, allow_pickle=False)`。第 t 行图像、状态在同一行动作执行前采集。示例 `reacher/reacher-8400elbow+.npz` 从第 0 至 12 行为 move+，第 13 至 31 行为 hold+。

| 键 | 数组形状与类型 | 含义 |
|---|---|---|
| rgb | [32,1,32,32,3] uint8 | 时间、视角、高、宽、RGB |
| state | [32,10] float32 | 两关节余弦、两关节正弦、目标平面坐标、两个角速度、末端相对目标的平面位移 |
| controls | [32,2] float32 | 原生两电机控制，按环境区间限幅 |
| time | [32] float64 | 秒，控制间隔 0.02 秒 |

首次同时满足末端距离 ≤ 0.03 米且关节角速度范数 ≤ 1 弧度每秒时，技能从 move 切为 hold。分段左闭右开，方向由采集指令确定。每行取 4 步未来动作，不能跨技能或回合。末尾不足的行填零并用 time_valid 排除，通道另用 control_valid。归一化分位边界和动作词对只用训练轨迹拟合。`weights/reacher_posttrain.npz` 的元数据包含二者。

原始闭环 `outputs/reacher_closed_loop.json` 记录初次留出回合。`outputs/reacher_flow_two.jsonl`、`reacher_flow_one.jsonl`、`reacher_feedback.jsonl`、`reacher_feedback_flow.jsonl` 存储新初态对照。按 seed 和 prompt 配对，trace 记录步号、距离、技能、肘部是否合规和执行的动作。最终指标从第 32 步重算。
