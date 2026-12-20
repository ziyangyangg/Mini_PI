> 历史归档。此处保留非神经模型与早期框架的说明。当前神经版本请看[项目首页](../../README.md)。

# Mini_PI　异构模态思维链课程验收

先读 [report.pdf](report.pdf)，汇报用 [presentation_notes.pdf](presentation_notes.pdf)。正式结果在 [summary.csv](../../results/summary.csv)。项目只依赖 Python 标准库，实测 macOS arm64、CPython 3.11.17、单进程 CPU。不下载任何模型。此项目是手写数值化的几何后端，复用了 Mini_PI 的高低层调用、递推状态和动作积分。完整神经 VLA 仍处于接口阶段。

## 先看模型自己生成哪条路线

在项目根目录运行。只有题面 p、budget 和随机种子进入生成。验证用的题目 id、解题器、真实高度、参考技能和真实链长不进入模型。参数 p 的训练范围为 0.8 至 1.2。

```bash
cd "$HOME/Desktop/Mini_PI"
python3 -B run_course.py one
python3 -B run_course.py one --setting A --training 17 --p 1.1446 --budget 5.075110661447439 --seed 1123724
python3 -B run_course.py one --setting C --training 17 --p 1.1446 --budget 5.075110661447439 --seed 1123724
python3 -B run_course.py one --setting C --training 17 --p 0.9761 --budget 4.9319291186481 --seed 1124292
python3 -B run_course.py one --setting B
python3 -B run_course.py one --setting C --bounded
```

第二、三条 Python 命令应产生相同首航点。A 在第二步直接结束，长度正确却违反检查点要求。C 先报告中央检查点，第三步才结束。第四条演示相反方向的错误，C 误报超预算。B 输出的 y、result 和 answer 以 1/200 为单位，检查器解码后评估。最后一条是独立事后修复。

## 复算与重建

复算无需重新训练。score 按冻结计划检查主实验，改写 results 中对应评分和表格。verify_experiment.py 另用不同几何公式复核主实验与追加实验的正常格式记录，不调用正式检查器。重复行或版本不符直接报错。计划内缺失的预测按失败计分。

```bash
python3 -B run_course.py score
python3 -B verify_experiment.py
python3 -B -m unittest discover -s tests -v
```

从头建立实验时，按顺序执行下面五步，或执行一次 `python3 -B run_course.py all`。这会重建生成的数据、权重、输出与评分，并重新测时。若需保留原计时，可在副本中进行。只有 configs、src、mini_pi、tests 和根目录 Python 文件是从零重建所需输入。

```bash
python3 -B run_course.py prepare
python3 -B run_course.py train
python3 -B run_course.py generate
python3 -B run_course.py score
python3 -B run_course.py audit
python3 -B verify_experiment.py
python3 -B -m unittest discover -s tests -v
```

## 按任务书核对

| 任务书 | 验收结论与边界 | 可查证据 |
|---|---|---|
| 第 5–7、11 页，任务与数据 20 分 | 自选预算审核绕障变体。两种符号与两种链长共存。同一 p 的体例不跨划分 | [协议](../../configs/experiment_plan.md)、[字段](../../data/README.md)、[检查器](../../mini_pi/route_checker.py) |
| 第 12–13 页，模型 20 分 | 已分别拟合并存档 A、B、C。只输入新题即可输出解、停止位与终值 | [采样](../../src/course_model.py)、[训练](../../src/train_planner.py)、[成本](../../results/training.csv) |
| 第 14 页，数学与改动 25 分 | 修复隐藏读出但仍暴露动作的漏洞，推导可见性受限的准确率与平方风险 | 报告第 4–6 页、[数值测试](../../tests/test_course_acceptance.py) |
| 第 15–17 页，实验 25 分 | 同一测试集三组自由生成。主差异为 A 对 C，高度输入可见。B 单独比较 | [配对](../../results/paired.json)、[覆盖](../../results/distribution.json)、[追加复核](../../results/repair.csv) |
| 第 17–19 页，复现与记录 10 分 | 已重建并独立复算。尚缺学生本人验证、分工和现场答辩 | [验证](../../results/verification.json)、[AI 记录](ai_usage.md) |

以上为评分维度的标称权重，未自评得分。固定槽位基础任务通过程序检查。没有申报未知类型、长链和通用机器人能力。

| 正式组 | 联合通过 | 解析 / 答案 | 长度 MAE | 说明 |
|---|---:|---:|---:|---|
| A | 2717/4608 | 100% / 100% | 0.000525 | 预算头看不到高度 |
| B | 4469/4608 | 100% / 100% | 0.001356 | 直接生成整数词，全离散反馈 |
| C | 4450/4608 | 100% / 100% | 0.000525 | 预算头看到高度 |

两种连续组首航点完全一致。主测试中 C 的 26 条越界未删除。约束版仅改首步分布端点，在额外 32 组新几何上复核，越界由 18 条降为 0 条。各组原始预测、逐条评分和训练参数在 outputs、results 和 weights 中。

## 正式实现入口

| 文件 | 作用 |
|---|---|
| [run_course.py](../../run_course.py) | 造题、训练、生成、评分、单题预测与事后复核命令 |
| [route_task.py](../../src/route_task.py) | 公开题面编码与离散词表 |
| [prepare_demonstrations.py](../../src/prepare_demonstrations.py) | 母题划分与示范标注，训练时才可使用参考解 |
| [train_planner.py](../../src/train_planner.py) 与 [ridge.py](../../src/ridge.py) | 分位点、频数与手写线性读出求解 |
| [course_model.py](../../src/course_model.py) | 正式模型 FittedPlanner、离散输入、连续专家和递推状态 |
| [experiment.py](../../src/experiment.py) 与 [experiment_io.py](../../src/experiment_io.py) | 训练、加载、冻结摘要、配对种子、存档 |
| [route_checker.py](../../mini_pi/route_checker.py) 与 [score_predictions.py](../../src/score_predictions.py) | 语义检查、逐条重算、分支指标和按几何族重采样 |
| [support_repair.py](../../src/support_repair.py) | 对已训练首步分布进行事后端点约束，另设互斥新题 |
| [verify_experiment.py](../../verify_experiment.py) | 第二种公式核验已存预测、评分与汇总 |

正式入口实例化 FittedPlanner，沿用 CourseChainModel.generate_latent 和 MiniPi.decide。直接实例化没有权重的通用基类只得到教学接口。早期 D 组的 256 次观测只有两种固定方向提示，以下保留的历史演示、模型设计和 PDF 均不参与正式比较。本文档上半部分与新报告对应当前实现。

---

## 历史演示与后续 VLA 接口

旧版回放见 [latent_feedback_demo.html](latent_feedback_demo.html)。保持同一道题，分别关掉高层或动作端的状态输入，观察预算判断和第二个航点。点“看阈值误判”可以定位三个真实失败。页面保存的是由代码计算的 4 × 256 条回放，重新训练后以命令输出为准。

[source_guide.html](../source_guide.html) 收录旧版文件、类和函数，当前源码以磁盘文件为准。核心入口在 [course_chain.py](../../mini_pi/course_chain.py) 的 `generate_latent` 与 [mini_pi_policy.py](../../mini_pi/mini_pi_policy.py) 的 `decide`。

## 先运行

```bash
cd "$HOME/Desktop/Mini_PI"
python3 -B route_feedback_demo.py
python3 -B inspect_policy_shapes.py
python3 -B -m unittest discover -s tests -v
```

仅需 Python 3.9 以上的标准库。第一条 Python 命令从零生成几何示范、拟合小模型、运行自由采样和配对干预。第二条检查将来的视觉模型形状，使用无数值替身。第三条检查通路、数值、文档和原有基线。不会联网或连接机器人。

## D 组怎样使用连续状态

每道题只从初始观测初始化一次 Z₀。下标 k 从 0 开始。每一轮的两条路径拿到同一份轮初状态。

1. 高层按初始观测 O₀、总指令 G、过去的技能和 Zₖ，选 Dₖ。
2. 低层按 O₀、Dₖ 和 Zₖ，产生动作块 Aₖ。它不读取过去的动作。Zₖ 在整块积分期间固定，更新 Z 后才重建下一块的缓存。
3. 状态模型按 Zₖ₊₁ = F(Zₖ, Dₖ, Aₖ) 演化一次。结果 Cₖ = r(Zₖ₊₁) 用于解释和检查，单独改显示值不会改变推理。
4. 停止头从 Zₖ₊₁ 预测是否结束。停止后从末状态预测 Y。没有停止而用完预算时只保留失败链。

每个 `ChainStep` 存储轮初状态、技能、动作、更新后状态、连续读出和停止位。`LatentAccess(high=True, action=True)` 控制 Z 在两个分支的可见性。正式 A/B/C 复用此递推接口。D 组的四个开关组合共享参数，不能等同于四次独立重新训练。

```python
from route_feedback_demo import problem, train_route_model
from mini_pi.course_chain import Experiment

model = train_route_model()
chain = model.generate(problem(up=True), Experiment.LATENT, seed=1)
for step in chain.steps:
    print(step.state_before, step.decision, step.result, step.state_after, step.stop)
print(chain.answer)
```

## 数值实验与边界

**任务**　沿用任务书第 11 页的固定长方形和两个航点。为了隔离高度的作用，把上绕或下绕作为题面指令，新增预算位。动作是归一化纵坐标 y/1.25，横坐标固定在 −1 和 1。高度在 [0.75,1.25] 内。第一航点确定后，高层判断若按同高续接，长度是否超过 2+2√2，低层生成第二个纵坐标。超预算路线也合法，只要类别正确。

**拟合**　种子 19 生成 512 条同题不同高度的示范。Z 有三个带监督的分量，分别是进度、带符号纵坐标和高度。用自己写的岭回归拟合方向、预算、动作、状态转移、停止和长度。状态转移使用技能与动作的交叉特征。长度头用二次特征，精确几何式仅用于制备标签和评分。这里测的是可解释的连续状态反馈，未做自监督 JEPA 训练。

**采样**　小例子对第一段使用均匀噪声 u 与示范高度的单调配对，拟合端点 μ+σu，第二段用独立噪声拟合续接。将 s=1 的噪声与 s=0 的端点线性插值，得速度 ((1−σ)x−μ)/(s+(1−s)σ)。沿用主策略的十次负步长 Euler 调用。解析仿射流只服务这个诊断，完整 VLA 的时间调制神经速度场仍待手写。

**评分**　种子 10000+4i，i 从 0 至 255，上下方向交替。这些是同一几何题的新采样，不用于评估跨场景泛化。高度、方向、预算、连续读出、停止和最终答案都要正确。续接、读出与长度的容差均为 0.01，长度按实际三条线段独立计算。冻结权重并屏蔽 Z 会带来分布改变，下表只能说明当前模型依赖哪条路径。

| 高层读 Z | 动作读 Z | 预算判断正确 | 航点同高 | 联合通过 |
|---|---|---:|---:|---:|
| 关 | 关 | 133 | 0 | 0 |
| 开 | 关 | 253 | 0 | 0 |
| 关 | 开 | 133 | 256 | 133 |
| 开 | 开 | 253 | 256 | 253 |

高层和动作都开放时，三次失败的高度约为 0.9990、1.0010、0.9961。它们都把分界附近的预算判断错了。固定指令和噪声，把高度从 0.80 换成 0.95，预算判断不变，第二个航点变化 0.15。再换成 1.20，高层发生翻转。低层的单独干预始终强制同一个技能，只用于测直接作用。

**与完整模型的关系**　D 组沿用同一个 MiniPi.decide、sample_actions、CourseChainModel.generate 和状态接口。绕障题使用小词表、恒等键值投影与仿射专家，不需要图像。机器人用的视觉编码器、注意力、FAST、神经流、优化器与真实数据采集仍保留教学黑箱。通用训练可由 teacher_windows 构建只含过去示范技能与动作所推状态的窗口，转移模型单独拟合。完整机器人联合训练尚未开展。

## 原始 π₀.₅ 框架的三条路径

1. **推理**　[MiniPi.decide](../../mini_pi/mini_pi_policy.py) 先让高层用观测和总目标生成子任务 H。低层用同一观测和 H 另建前缀，积分出一块动作。当前接口不允许传入教师子任务或正确动作。
2. **训练**　[MiniPi.compute_loss](../../mini_pi/mini_pi_policy.py) 先用高层真标签教语言分支，再用该子任务构造低层条件。先训子任务与 FAST，后训练加入连续流。两条动作监督分开读取未接触标签的同一低层前缀。这里只覆盖同时有语言和动作标注的样本。
3. **作业**　[CourseChainModel.generate](../../mini_pi/course_chain.py) 用自己的决策和预计结果继续生成，模型先决定停止，再输出答案。读到真实环境新图像属于 [在线重规划](../../mini_pi/online_rollout.py)，两种结果分别计分。

## 一个样本从哪里走到哪里

示例是批量为 1 的教学配置。V 表示相机数，K 表示一块中的动作行数，A 表示每行的通道数。各轴的含义比示例数字更重要。

| 变量 | 默认形状 | 含义 |
|---|---|---|
| O | RGB [1,2,32,32,3] 与本体 [1,8] | 两个视角，图像和状态都在动作之前采样 |
| 高层前缀 | [1,64,128] | 32 个图像位置、24 个目标词位置、8 个状态位置 |
| H | [1,8] | 最多 8 个子任务词位置，含结束符和补齐 |
| 低层前缀 P | [1,48,128] | 把总目标换为子任务，重新编码 |
| 每层前缀 K 或 V | [1,48,1,32] | 三层各一对，4 个查询头共用 1 个键值头 |
| F | [1,16] | 训练时由示范块生成的 FAST 标签容量 |
| X 与速度 | [1,4,8] | 一次采样迭代更新整块，动作专家内部宽度 64 |
| C、E、Y | [1,4]、布尔值、[1,1] | 课程版暂定的连续结果、停止与答案，需按选题再定语义 |

默认视觉模型的 Z 宽 16，开放时前缀为它额外留一个位置，高层另保留过去的技能词位置。默认每块生成 4 行，积分 10 次。每次执行几行由部署选择。整条课程链最多 6 轮，预算耗尽仍未停止就没有答案。四个数分别控制不同的事情，都不表示真实任务长度。

## 掩码计划

每行是查询者。高层和低层各有一份 P。右移表示用前一个符号预测当前符号。下表由 MaskPlan.materialize 实现，显式标注每个键的归属和缓存偏移。几何实验没有调用 Transformer。

| 查询 | 可读前缀 | 自身 | 不可读 |
|---|---|---|---|
| P 图像、提示和状态 | 当前 P | 双向 | H、F、X 的待预测内容 |
| H 高层语言 | 高层 P | 右移因果 | F、X |
| F 动作符号 | 低层 P | 右移因果 | X |
| X 带噪动作 | 低层 P | 块内双向 | F |

高层生成完的 H 会作为低层的新提示进入低层 P。X 在同一次前向中不能回写 P。正式 C 组只把预测的高度槽送往下一次离散决策。D 组新增的 Z 是整块共享的连续前缀条件，独立于动作噪声 X。

## 每个文件负责什么

### 模型与数据

| 文件 | 主要职责 |
|---|---|
| [mini_pi/__init__.py](../../mini_pi/__init__.py) | 导出 MiniPi 和 MiniPiConfig |
| [mini_pi_config.py](../../mini_pi/mini_pi_config.py) | 宽度、块长、头数、生成预算和形状检查 |
| [tensor_contracts.py](../../mini_pi/tensor_contracts.py) | 观测、题目、教师窗口、前缀、缓存和决策的类型 |
| [episode_data.py](../../mini_pi/episode_data.py) | 原始回合、证据标注、按同源初态划分、训练集统计及切窗 |
| [mini_pi_policy.py](../../mini_pi/mini_pi_policy.py) | 策略主入口与训练、推理的实际调度 |
| [vision_language.py](../../mini_pi/vision_language.py) | 图像切块、视觉 Transformer、状态分箱、前缀及语言解码 |
| [fast_action_codec.py](../../mini_pi/fast_action_codec.py) | 动作 DCT、量化、自学符号词表和往返重建 |
| [action_expert.py](../../mini_pi/action_expert.py) | 低层动作后缀、时间调制与速度输出 |
| [flow_matching.py](../../mini_pi/flow_matching.py) | 加噪训练对、采样初值及反向 Euler 更新 |

### 需要自己写的基础层

| 文件 | 主要职责 |
|---|---|
| [layers/__init__.py](../../mini_pi/layers/__init__.py) | 自写层包的边界 |
| [linear_and_embedding.py](../../mini_pi/layers/linear_and_embedding.py) | 参数初始化、线性映射和词嵌入 |
| [activation_functions.py](../../mini_pi/layers/activation_functions.py) | Sigmoid、SiLU、GELU 和掩码 Softmax |
| [normalization_and_regularization.py](../../mini_pi/layers/normalization_and_regularization.py) | LayerNorm、RMSNorm、AdaRMSNorm、Dropout 与解耦权重衰减 |
| [position_and_time.py](../../mini_pi/layers/position_and_time.py) | 位置编号、RoPE 和流时间特征 |
| [attention_mask.py](../../mini_pi/layers/attention_mask.py) | 前缀、文本、FAST、动作之间的读取权限 |
| [multi_query_attention.py](../../mini_pi/layers/multi_query_attention.py) | 分支投影、共享键值头、点积与输出投影 |
| [transformer_block.py](../../mini_pi/layers/transformer_block.py) | 单层注意力、前馈和门控残差 |

### 训练、部署和验收

| 文件 | 主要职责 |
|---|---|
| [training_objectives.py](../../mini_pi/training_objectives.py) | 分阶段监督、交叉熵、有效位置上的流误差与加权 |
| [training_loop.py](../../mini_pi/training_loop.py) | 逐批训练、手写 AdamW 与保存恢复接口 |
| [online_rollout.py](../../mini_pi/online_rollout.py) | 高低层刷新频率、控制单位与原生环境接入 |
| [course_chain.py](../../mini_pi/course_chain.py) | 结果回写、停止、答案和 A/B/C/D 四个设置 |
| [independent_evaluation.py](../../mini_pi/independent_evaluation.py) | 独立检查、首错、四项比率、误差与生成成本 |
| [latent_dynamics.py](../../mini_pi/latent_dynamics.py) | 状态转移接口、两条读取路径以及因果训练窗口 |
| [route_dynamics.py](../../mini_pi/route_dynamics.py) | 课程绕障数值模型、仿射流、状态转移和读出 |
| [route_feedback_demo.py](../../route_feedback_demo.py) | 生成示范、拟合参数、自由生成、独立计分及配对检验 |
| [test_latent_feedback.py](../../tests/test_latent_feedback.py) | 验证状态连续性、因果顺序、两路干预与失败处理 |
| [inspect_policy_shapes.py](../../inspect_policy_shapes.py) | 只在预览时接入形状替身 |
| [test_architecture.py](../../tests/test_architecture.py) | 检查信息路径、阶段开关、说明覆盖与依赖 |

## 尚待实现的视觉模型

- **独立实现**　从随机初值出发。当前不导入 PyTorch、JAX、OpenPI、Transformers 等。暂未选定底层张量与求导工具，也没有写反向传播。布尔掩码已手写并测试，神经层、激活、归一化和优化器仍保留自己的接口。
- **缩小方式**　共享语言主干宽 128，动作专家宽 64。适配的首个接口是连续控制，8 维只是示例。用自建词表和独立状态 ID，未复用 PaliGemma 或现成 FAST。原生类别动作需另设控制头，FAST 不能替代它。
- **训练假设**　使用同一窗口产生两种离散监督，后训练暂留论文的流权重 10。实际尺度要等归约方法和梯度检查通过后决定。机器人题目与示范采集尚未选定，没有预置虚构物理。
- **验收边界**　代码中的普通方法负责连线。抛出 NotImplementedError 的地方是待写的黑箱。检查用例验证接口调用和可见性声明，真实掩码、梯度、物理轨迹和任务效果仍待后续测试。

## 与原始材料对读

- 桌面同目录的 [pi05_hybrid_reasoning_math.pdf](../../docs/pi05_hybrid_reasoning_math.pdf) 第 5–15 页解释主干与动作专家，第 17–24 页说明课程扩展。大作业任务书第 5–7、12–18 页规定整链生成和验收。
- 之前桌面 Pi05_From_Zero 目录的两份教程提供采集、标注、教学练习与评测的顺序。[Zero2Robot](https://zero2robot.com/) 5.1、5.4、5.5 章分别对应视觉、VLA 和动作分词。
- [π₀.₅ 论文](https://www.pi.website/download/pi05.pdf) IV-A 至 IV-E 和附录 E 图 18 给出高低层分工、分阶段训练与掩码依据。
- 固定对读 OpenPI 的 [pi0.py](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0.py#L106-L279)、[gemma.py](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/gemma.py#L113-L330) 和 [tokenizer.py](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/tokenizer.py#L21-L47)。公开低层入口负责条件动作生成。这里另外按论文组织高层语言和 FAST 监督，并将课程要求单独封装。工程未复制或引入该仓库的模型实现。
