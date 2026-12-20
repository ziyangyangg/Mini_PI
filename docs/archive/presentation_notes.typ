#let ink = rgb("#142C40")
#let muted = rgb("#496171")
#let teal = rgb("#006D68")
#let accent = rgb("#A94020")
#let cool = rgb("#EDF6F5")
#let pale = rgb("#F2F6F8")
#let rule = rgb("#CAD7DB")
#let sans = ("Arial","Hiragino Sans GB","Songti SC")
#let bodyfont = ("Libertinus Serif", "Hiragino Sans GB","Songti SC")
#set document(title:"Mini_PI  |  课程答辩讲义",author:"Mini_PI")
#set page(paper:"a4", margin:(left:49pt,right:49pt,top:57pt,bottom:53pt),
  header:context [#set text(font:sans,size:8.2pt,fill:muted)
   #text(weight:"bold",fill:teal)[MINI  PI   /   课程实验] #h(1fr) 异构模态生成与思维链建模 #h(6pt) · #h(6pt) Mini_PI
   #v(3pt)#line(length:100%,stroke:.55pt+rule)],
  footer:context [#set text(font:sans,size:8.7pt,fill:muted)
  #line(length:100%,stroke:.5pt+rule)
  #v(3pt)#text(weight:"bold")[MINI  PI] #h(5pt) / #h(5pt) $pi_(0.5)$ 架构启发的条件生成实验 #h(1fr) #text(weight:"bold",fill:teal)[#counter(page).display("01")] #h(3pt) / #h(3pt) #counter(page).final().at(0)])
#set text(font:bodyfont, size:14pt, lang:"zh", region:"CN",fill:ink)
#set par(justify:true,leading:.87em,spacing:1.06em)
#set math.equation(numbering:none)
#show math.equation: set text(font:"STIX Two Math", size:1.04em)
#show math.equation.where(block:true): set block(above:9pt,below:9pt)
#show raw: set text(font:("DejaVu Sans Mono","Hiragino Sans GB"),size:.86em,fill:rgb("#294A60"))
#show strong: set text(font:sans,weight:"bold")
#show link: set text(fill:teal)
#show heading.where(level:1): it => block(above:8pt,below:14pt)[
  #set par(justify:false,leading:5pt)
  #text(font:sans,weight:"bold",size:23pt, fill:ink)[#it.body]
]
#let tag(x) = text(font:sans,size:8.9pt,weight:"bold",fill:teal,tracking:.25pt)[#x]
#let pagehead(section,title)={
  pagebreak()
  tag(section)
  heading(level:1)[#title]
}
#let sec(x) = block(above:14pt,below:8pt,breakable:false)[#text(font:sans,weight:"bold",size:15pt,fill:teal)[#x]]
#let lead(body) = block(above:2pt,below:9pt)[#set par(leading:6.6pt);
#text(font:sans,size:15pt)[#body]]
#let aside(title, body, warn:false) = block(width:100%,inset:(x:11pt,y:9pt),fill:if warn {rgb("#FDF2EC")} else {cool},
  stroke:(left:2.1pt+if warn {accent}else{teal}),above:9pt,below:8pt,breakable:false)[
  #set text(size:13pt)
  #set par(leading:5.9pt,spacing:5pt)
  #text(font:sans,weight:"bold",fill:if warn {accent}else{teal})[#title] #h(4pt) #body]
#let small(body)=block(above:4pt,below:6pt)[#set text(size:12pt,fill:muted);
#set par(leading:4.6pt,justify:false);
#body]
#let src(body)={
  v(1fr)
  block(width:100%,above:6pt,below:1pt,breakable:false)[
    #set text(font:sans,size:8.7pt,fill:muted)
    #set par(leading:3.9pt,justify:false)
    #line(length:12pt,stroke:1.25pt+teal) #h(4pt) #body]
}
#let tbl(cols, ..cells) = block(width:100%,above:8pt,below:8pt)[
  #set text(font:sans,size:12.4pt)
  #set par(justify:false,leading:5.45pt,spacing:3pt)
  #table(columns:cols,align:left+horizon,stroke:none,
   inset:(x:6.5pt,y:7.1pt),
   fill:(_,row)=> if row==0 {ink} else if calc.odd(row) {pale} else {white},
   ..cells.pos().enumerate().map(((i,c))=>if i < cols.len(){text(fill:white,weight:"bold",size:11pt)[#c]}else{c}),
   table.hline(stroke:.55pt+rule))
]

#import "../figures.typ": routeplot
#tag[课程答辩讲义　/　0–3 分钟]
= 总长度正确，为什么任务仍然失败？
#lead[Mini_PI 在多解绕障题上生成路线、航点、预算分支、停止位和终值。我们要验证一个具体问题，模型能否根据自己刚生成的连续高度，做出正确的下一步离散选择？]
#align(center,scale(x:130%,y:130%,reflow:true,routeplot))
#sec[同一道题允许多种答案]
给定水平间隔 $p=1$，预算 $b=2+2 sqrt(2)$，障碍是边长为 1 的闭正方形。选定方向后，首个航点为 $(-1,y)$，其中 $abs(y) in [0.75,1.25]$。模型需要选择方向和高度，题目没有指定唯一一条参考解。
#tbl((1fr,1.1fr,1.8fr,2fr),
[首技能],[纵坐标],[路径长度],[随后应当生成],
[上绕],[1.15],[约 5.048],[OVER、EXIT，再停止],
[下绕],[−0.85],[约 4.625],[WITHIN，再停止])
#sec[一个可在黑板上验证的反例]
假设超预算时必须在 $x=0$ 报告同高检查点。把它删掉，中央两段线段各长 1，变为一段长 2 的水平线。总长不变，整条链已经违反规则。于是同一个模型可以在所有题上答对长度，却在大量题上漏掉必要的检查。
#aside[要分别报告的量][可解析率、长度答案正确率、整链合法率、联合成功率。计错时找第一个违反语义的位置，再讨论后续错误。]
#src[原型取自课程任务书第 11 页。几何尺寸、公开预算与检查点为本项目定义。详见技术报告第 2 页。]

#pagehead[课程答辩讲义　/　3–7 分钟][为什么高层需要读到高度]
#sec[可验证的上界]
预算分界高度 $q=sqrt(((b-2)/2)^2-p^2)$。在参考分布中，方向不包含高度信息，高度 $H$ 独立均匀分布在 0.75 和 1.25 之间。已知题面和方向的情况下，预算内概率为
$ rho=P(H <= q | p,b,s) =2(q-0.75). $
看不到 $H$ 时，任何与它条件独立的随机选择都只能混合两种猜法。取较大者就达到条件最优正确率 $max(rho,1-rho)$。
#tbl((1fr,1fr,1.2fr,1.5fr),
[分界高度],[预算内概率],[盲猜最优选择],[理论正确率],
[0.90],[30%],[OVER],[70%],
[1.00],[50%],[任选其一],[50%],
[1.10],[70%],[WITHIN],[70%])
#aside[最容易犯的错][隐藏连续读出却保留历史动作，仍然能算出 $H=1.25 abs(a_1)$。这个条件下，上面的盲猜上界不适用。必须在写入高层缓存时去掉动作本身。]
#sec[改一处，检验两个预测]
A 与 C 使用同一训练集、方向抽样、高度噪声、相同数量的权重槽和监督。预算头使用 $(1,p-1,b-4.83,s,gamma (hat(h)-1))$。A 把 $gamma$ 固定为零，C 固定为一，训练与推理保持一致。两个预测是首航点不变，C 的预算和联合正确率提高。
#sec[为什么采用这样的模型]
第一步抽取方向和连续分位点，手写仿射流生成航点。每步只更新一次状态。后续技能由离散头选择，停止头批准后从末状态预测长度。B 把中间坐标、连续读出和答案都改为整数词。推理过程无参考轨迹、真实长度或仿真器反馈。
#src[技术报告第 3–6 页给出条件分布、速度推导、训练目标和可见性假设。]

#pagehead[课程答辩讲义　/　7–11 分钟][同样的首航点，两个不同的决定]
#sec[用已保存的第 17 号训练权重演示]
题号 g11446-2，采样种子 1123724。题面为 $p=1.1446$，$b=5.075110661447439$。两组第一步都选 UP，纵坐标均为 1.092179，实际路线长约 5.164151。
#tbl((.7fr,1.2fr,1.4fr,1fr,1.2fr),
[组别],[第一步],[第二步],[第三步],[判定],
[A],[UP],[WITHIN，停],[无],[长度对，链错],
[C],[UP],[OVER],[EXIT，停],[全部通过])
两组都给出约 5.163747 的长度。检查器依据首航点判定应当越过中央检查点。A 的第一个错误是第二步技能，停止错误随之发生。
#sec[冻结测试上逐题配对]
#tbl((1.5fr,.9fr,.96fr,1.08fr,1.03fr),
[组别],[预算正确],[答案正确],[联合成功],[长度 MAE],
[A 关闭高度],[59.29%],[100%],[58.96%],[0.000525],
[B 全离散],[96.98%],[100%],[96.98%],[0.001356],
[C 开放高度],[97.14%],[100%],[96.57%],[0.000525])
#aside[主要证据][每组 4,608 次生成，C 相对 A 净增加 1,733 次联合成功，提升 37.61 个百分点。独立几何族只有 32 个。按母题重采样估计的条件分位区间为 35.96 至 39.26 个百分点。]
#sec[怎样解释全离散组]
B 多成功 19 次。连续版本的长度误差较小。B 的网格步长、首步概率表和计算开销不同，无法把组间差距全部归结为表示类型。三种方案都能生成两种方向。C 在每个题面与训练种子的 16 次采样中均产生过两个方向的合法解。
#src[现场重放命令见 README 的第一个命令块。配对样例见报告第 8 页，指标分母见第 7 页。]

#pagehead[课程答辩讲义　/　11–15 分钟][连续反馈仍会在哪些地方失败]
#sec[失败一　预算边界附近]
g9761-0，训练种子 17，采样种子 1124292。真实路线长约 4.916709，预算约 4.931929，应该直接选择 WITHIN。C 错选 OVER，A 在这条记录上通过。开放高度提供了必要信息，有限线性头仍需学会近似非线性分界。
#tbl((1.33fr,.87fr,.87fr,1.45fr),
[离预算阈值的距离],[尝试数],[预算错],[联合通过],
[不超过 0.02],[406],[126],[280],
[大于 0.02 至 0.05],[572],[6],[566],
[大于 0.05],[3,630],[0],[3,604])
#sec[失败二　仿射分布的端点越界]
最后一行还有 26 条联合失败。分位点回归的端点可能略超指定高度范围。修复时先把两个分位端点约束在合法区间，再从它们恢复均值和斜率。新动作是两个端点的凸组合，首航点必定在合法范围内。
#aside[另用 32 个新母题复核][原 C 和约束版 C 各生成 4,608 条，越界从 18 降至 0。预算误判从 157 增至 159。最终多通过 16 条。这个修改改变了生成的高度，不能当作原高度可见性消融的重复证明。]
#sec[结论与范围]
在本题中，让高层读取本次已经生成的高度，会显著改变下一步技能的正确率。相同的总长度可能对应不同合法性。该结论局限于自建的短链几何任务。模型用离散词与可监督连续状态表达依赖，目前没有在真实机器人上测得的成功率。
#small[AI 参与了题目扩展、算法设计、实现、数值复核和材料草拟。使用记录和待亲自核验的工作见随附研究记录。]
#src[主实验与事后约束实验分别对应技术报告第 7–9 页。]

#pagehead[讨论　/　预留 5 分钟][怎样验证这些结论的边界]
#sec[问　题目给出预算，能直接算出标签吗？]
只能算出阈值。需要与本次生成的高度比较，题面中没有这个量。若模型固定生成同一种高度，预算误判可能减少，却会丧失多解覆盖。我们同时报告方向覆盖和高度分箱，并在 A、C 间保持第一航点逐条一致。
#sec[问　为什么 A 有时超过某个理论参照？]
公式针对参考分布、无限样本和条件独立。冻结题面参照为 58.95%，A 预算正确率为 59.29%。训练得到的是有限样本的经验分布，测试也有抽样误差。两者接近，分母和概率对象并不相同。
#sec[问　模型是否真的自己决定停止？]
终止位是当前技能独热特征上拟合的分类器。合法语法固定了 OVER 后只能接 EXIT。上下方向、预算类别和停止位由模型输出。把停止参数改成每轮都停，会出现一步短链，检查器拒绝。此处没有证明能在未知类型的任意长链上规划。
#sec[问　有没有调用现成的路径求解器？]
标签器用几何公式构造示范。预测阶段依赖频率表、手写线性映射、状态更新与已拟合的采样分布。独立检查器在预测落盘后使用实际几何复算。成本和正确性均针对同一份预测。
#sec[问　与完整 π₀.₅ 有哪些距离？]
复用了高低层条件生成、动作块积分和状态接口。首个随机动作使用低维仿射输运，神经速度场、视觉语义主干和机器人数据训练尚未完成。结果只能用来论证本课程任务上的依赖关系。
#src[独立复核实际覆盖 24 个输出文件、29,952 条预测。复核范围及复现入口见技术报告第 10 页。]
