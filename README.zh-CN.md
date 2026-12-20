# Mini_PI · 从零训练一个小型异构生成模型

**先运行 `run_checks.command`，再读 `report.pdf` 第 7 页。** 固定同一题、同一噪声，让预算头看到自己刚生成的高度，第二步会改变。即使末尾长度答对，整条链仍然可能非法。可以在下方用三条命令复现。打开 [dataflow_inspector.html](dataflow_inspector.html) 可切换样例，展开实测值并比较同一初态的距离曲线。重跑完整实验和八段检查后，可用 `bash mini_pi.sh build_dataflow_view.py` 更新页面。

这里有两组独立实验，复用网络实现，各自随机初始化、采集数据和训练。课程主实验是任务书第 11 页绕障题的预算变体。机器人扩展在 Gymnasium 原生 MuJoCo Reacher-v5 中验证相机、指令、动作块和真实反馈。两组分开计分。手写实现借鉴 π₀.₅ 的高低层条件、离散预训练和连续动作后训练。规模、词表和任务都有缩减，共用固定槽位模板，尚未实现通用机器人策略。

[英文说明](README.md) · [变量与张量](docs/variables.md) · [源码索引](docs/source_guide.html) · [课程报告](report.pdf)

## 1　先验收，不重新训练

在本机 Finder 里双击 `run_checks.command`，或在终端运行

```bash
cd "$HOME/Desktop/Mini_PI"
bash run_checks.command
```

这会逐段运行数值断言，生成本次独立记录 `runs/dataflow_all.json`，然后运行 47 项回归测试。不下载模型、不重新采集、不调用图形环境。每段完成后立即记录状态，遇到失败保留原因并停下。单段运行示例为 `bash mini_pi.sh monitor_network.py --stage chain`，单段记录单独保存。八段检查通过表示计算与记录一致，不能把机器人闭环性能判成通过。

| 次序 | --stage | 要查的故障 | 本次观测 |
|---|---|---|---|
| 1 | data | 初态重复、标签错位、动作越过技能边界 | 48 组，训练 2,048 窗，验证与测试各 512 窗 |
| 2 | gradients | 线性、嵌入、激活、归一化反传错 | 21 个数值差分点，最大绝对差 3.25×10⁻¹⁰ 以内 |
| 3 | attention | 未来标签泄漏、掩码全空 | 早期输出变化 0，全空概率和 0 |
| 4 | flow | 插值方向、无效动作、重复编码 | 8 次速度调用，低层前缀只编码 1 次 |
| 5 | training | 断梯度、阶段切换、恢复参数 | 流损失能传回视觉和语言，恢复后下一次更新差 0 |
| 6 | chain | 高度旁路、读取教师、超限伪造答案 | 干预高度时 A 分数不变，C 翻转，禁用停止时不给答案 |
| 7 | scoring | 预测错行、权重错配、错误分母 | 20,736 条验证及测试预测由另一公式复核，分歧 0 |
| 8 | robot | 指令无效、终态统计错误 | 固定噪声改指令，127/128 个窗口改变技能，另核对 128 份仿真记录 |

### 环境

训练使用 macOS arm64 CPU、CPython 3.12.15、NumPy 2.4.4，限制数值库单线程。原生仿真使用已安装的 Gymnasium 1.4.0、MuJoCo 3.15.0 和 NumPy 2.4.6。手写数组求导、线性、嵌入、归一化、正则化、激活、位置编码、注意力、掩码、前馈、动作编解码、损失、AdamW 及积分器。NumPy 主要负责数组、矩阵运算、随机采样和存盘。仿真器负责物理与相机。

`mini_pi.sh` 在本机选择已有的两个 Python 环境。其他电脑可在解压后的项目目录配置，以下仅为新建环境时的命令。已装好 NumPy 可直接使用当前 Python。第二个环境的仿真依赖涉及现场采集和闭环重跑。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install numpy==2.4.4
export MINI_PI_PYTHON="$PWD/.venv/bin/python"
python3.12 -m venv .sim
.sim/bin/python -m pip install numpy==2.4.6 gymnasium==1.4.0 mujoco==3.15.0
export MINI_PI_MUJOCO_PYTHON="$PWD/.sim/bin/python"
```

## 2　从权重生成一条自己的链

```bash
bash mini_pi.sh evaluate_neural_course.py --one A --training 17 --p 1.1446 --budget 5.03602977049311 --seed 1123476
bash mini_pi.sh evaluate_neural_course.py --one C --training 17 --p 1.1446 --budget 5.03602977049311 --seed 1123476
bash mini_pi.sh evaluate_neural_course.py --one C --training 17 --p 0.9761 --budget 4.928472535765101 --seed 1124604
```

前两条都生成 UP，高度约 0.975651，按生成的高度重算长度约 5.007992。预算足够，第二步应为 WITHIN 并停止。A 错误增加了检查点，C 通过。第三条 C 也错了，长度约 4.927218，距预算仅约 0.00125。记录中的 `prediction` 或 `pred` 是模型生成，`score` 是独立核验。换一个 p、预算及采样种子即可输入新题。单题输出不改动实验记录。

| 正式设置 | 参数量含任务头 | 整链和答案都通过 | 可解释的比较 |
|---|---:|---:|---|
| A　预算头看不到已生成高度 | 12,355 | 2,895 / 4,608，62.83% | 仍允许最终长度头看见高度 |
| B　中间值与答案均为整数词 | 9,523 | 4,582 / 4,608，99.44% | 以 1/200 为步长，算力和分辨率均有差异 |
| C　预算头读取已生成高度 | 12,355 | 4,570 / 4,608，99.18% | A/C 的首步及非预算头逐项一致 |

每组分母为 32 个母题 × 3 个预算 × 3 个训练种子 × 16 次抽样。C 相对 A 改对 1,699 次、改错 24 次，净增 36.35 个百分点。按母题重抽样的条件区间为 [33.98, 38.80] 个百分点。C 的 38 次错误都在高度离阈值不超过 0.02 的 541 次抽样中。B 的通过数最高。A/C 的高度向中间集中，不能把任务完成率当成均匀分布拟合度。完整分支与耗时见 `results/net_summary.csv`。

## 3　从零重建课程实验

以下重建命令会更新同名数据、权重和结果。要保留交付时的精确计时，可在解压副本中重跑。目录中已含完整数据、模型和原始记录。

```bash
mkdir -p data weights outputs results
bash mini_pi.sh run_course.py prepare
bash mini_pi.sh train_neural_course.py
bash mini_pi.sh monitor_network.py --stage chain
bash mini_pi.sh evaluate_neural_course.py
bash mini_pi.sh evaluate_neural_course.py --score-only
bash mini_pi.sh monitor_network.py --stage scoring
```

先生成 384 道题及三份各 2,880 条的训练示范，逐条通过独立检查。A/C 先用 60 步离散监督，再给速度专家 120 步联合训练。B 只用离散监督训练 180 步。每个设置另外训练 700 步预算、停止、答案头。训练用示范前缀，推理不访问示范或求解器。所有操作与数值槽位共享固定模板，后续等高坐标沿用首航点，若需要再续接则使用 EXIT。有效步数和停止由模型输出。超过 4 步仍未停止记失败。

`--score-only` 从原始输出复算表格，按题面与权重摘要校验版本，不重新采样。重新训练后请先重生成预测。神经版文件以 `net_` 开头。`run_course.py all` 重跑旧的几何数值对照，供历史对照和部分旧测试使用。若只复制源代码和配置，从空目录重建所有历史产物，请额外执行该命令。旧报告、旧自检与几何动画只解释当时的模型，归档说明见 `docs/archive/README.md`。

## 4　原生机器人演示

```bash
# Optional. Skip collection to use the 96 bundled episodes.
bash mini_pi.sh collect_reacher.py
bash mini_pi.sh monitor_network.py --stage data
bash mini_pi.sh train_reacher.py
bash mini_pi.sh monitor_network.py --stage training
bash mini_pi.sh evaluate_reacher.py
bash mini_pi.sh check_reacher_feedback.py
bash mini_pi.sh monitor_network.py --stage robot
```

相机渲染要求本机图形环境。请像脚本一样单独启动评测环境。复测时，直接复用采集环境曾造成一个回合的终点相差约 1.6 毫米。单独创建评测环境时，四组各抽查一个回合均与归档逐步一致。原生模型的 XML、关节参数及积分器均保持原样。采集时用逆运动学和关节反馈生成两种肘部方向示范。部署时只输入当前观测和任务指令，低层读取网络自己生成的子任务。归一化与动作词表只拟合训练组。网络为 33,744 个预训练参数，后训练共 42,960 个参数。用 180 次离散更新和 480 次联合更新，预测 4×2 动作块。

留出集技能正确率 93.55%，归一化有效块 MSE 为 0.08517。首次 16 个闭环回合中有 3 次曾进入目标，末步成功 0 次。事后用训练回合终态和关节结构先验额外学习小型反馈控制器，在另外 16 个初态、每个两条指令上配对测试。每两步或每步重新采样的纯流策略都为 0/32。技能加纠偏为 32/32，混入 10% 流动作也为 32/32。成功要求第 32 步末端距离不超过 3 厘米且肘部方向正确。**不能据此把成功归因于流动作或视觉，当前仅验证了 Reacher 的两条短指令。** 未使用真实机器人。

## 5　沿一份样本读代码

| 任务书要求 | 先看这里 | 接着核查 |
|---|---|---|
| 第 5–7、11 页，任务与数据 | `src/prepare_demonstrations.py`、`mini_pi/episode_data.py` | `data/README.md`、`configs/experiment_plan.md` |
| 第 12–13 页，异构生成 | `mini_pi/mini_pi_policy.py` 的 compute_loss 与 decide | `mini_pi/vision_language.py`、`mini_pi/action_expert.py`、`mini_pi/flow_matching.py` |
| 网络底层 | `mini_pi/autodiff.py`、`mini_pi/parameters.py` | `mini_pi/layers/`、`mini_pi/fast_action_codec.py`、`mini_pi/training_loop.py` |
| 第 14 页，数学与改动 | `report.pdf` 第 4–5 页、`configs/network_plan.md` | `mini_pi/neural_route.py` 的 budget 与 sample_route、`results/net_paired.json` |
| 第 15–17 页，实验与分析 | `configs/neural.json`、`train_neural_course.py`、`evaluate_neural_course.py` | `mini_pi/route_checker.py`、`src/score_predictions.py`、`results/net_distribution.json` |
| 机器人扩展 | `mini_pi/online_rollout.py`、`mini_pi/feedback_controller.py` | `results/reacher_training.json`、`results/reacher_closed_loop.json`、`results/reacher_compare.json` |
| 第 18–19 页，复现与汇报 | `report.pdf`、`docs/presentation_notes.pdf`、`ai_usage.md` | `monitor_network.py`、`tests/`、`docs/` 下的排版源文件 |

旧的 `inspect_policy_shapes.py` 仅打印形状调度。逐段数值请用这里的验收入口。课程报告与数学材料保留 AI 和学生验证的边界，成员姓名、实际分工、本人复核尚待如实记录。
