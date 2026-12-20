#let ink = rgb("#142C40")
#let muted = rgb("#496171")
#let teal = rgb("#006D68")
#let accent = rgb("#A94020")
#let cool = rgb("#EDF6F5")
#let pale = rgb("#F2F6F8")
#let rule = rgb("#CAD7DB")
#let sans = ("Arial","Hiragino Sans GB","Songti SC")
#let bodyfont = ("Libertinus Serif", "Hiragino Sans GB","Songti SC")
#set document(title:"Mini_PI  |  神经模型与控制实验 答辩讲义",author:"Mini_PI")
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
  #text(font:sans,weight:"bold",size:21pt, fill:ink)[#it.body]
]
#let tag(x) = text(font:sans,size:8.9pt,weight:"bold",fill:teal,tracking:.25pt)[#x]
#let pagehead(section,title)={
  pagebreak()
  tag(section)
  heading(level:1)[#title]
}
#let sec(x) = block(above:14pt,below:8pt,breakable:false)[#text(font:sans,weight:"bold",size:15pt,fill:teal)[#x]]
#let lead(body) = block(above:2pt,below:9pt)[#set par(leading:6.6pt);
#text(font:sans,size:13.2pt)[#body]]
#let aside(title, body, warn:false) = block(width:100%,inset:(x:11pt,y:9pt),fill:if warn {rgb("#FDF2EC")} else {cool},
  stroke:(left:2.1pt+if warn {accent}else{teal}),above:9pt,below:8pt,breakable:false)[
  #set text(size:11.8pt)
  #set par(leading:5.9pt,spacing:5pt)
  #text(font:sans,weight:"bold",fill:if warn {accent}else{teal})[#title] #h(4pt) #body]
#let small(body)=block(above:4pt,below:6pt)[#set text(size:10.35pt,fill:muted);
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
  #set text(font:sans,size:12.5pt)
  #set par(justify:false,leading:5.45pt,spacing:3pt)
  #table(columns:cols,align:left+horizon,stroke:none,
   inset:(x:6.5pt,y:7.1pt),
   fill:(_,row)=> if row==0 {ink} else if calc.odd(row) {pale} else {white},
   ..cells.pos().enumerate().map(((i,c))=>if i < cols.len(){text(fill:white,weight:"bold",size:9pt)[#c]}else{c}),
   table.hline(stroke:.55pt+rule))
]

#import "figures.typ": routeplot
#tag[现场讲义　/　0–3 分钟]
= 如果总长度正确，为什么任务仍然失败？
#lead[给定起终点间隔和预算，模型自己选择方向和高度。超出预算的路线仍被允许，但必须报告中央检查点。这样可以单独考核后续技能是否依赖连续结果。]
#align(center,scale(x:140%,y:140%,reflow:true,routeplot))
#sec[同一道题的两种合法执行]
取 $p=1,b=2+2 sqrt(2)$。下绕选 0.85，路程约 4.625，直接到右航点停止。上绕选 1.15，路程约 5.048，先到中央，再到右航点。插入共线检查点不会改变总长度。
#sec[样例的配对反例]
实际测试中，g11446-0 的模型先生成上绕 0.975651，路程约 5.007992，预算约 5.036030。A 多报中央点，C 直接过去。两组答案都正确，只有 C 通过整链检查。
#aside[应当检验的量][方向、连续高度、预算分支、终止位和最终长度。所有尝试都进分母。]
#src[课程任务书第 11 页为原型。预算审核与分组规则见技术报告。]
#pagehead[现场讲义　/　3–6 分钟][高度信息究竟值多少？]
#sec[参考分布的上界]
阈值 $q=sqrt(((b-2)/2)^2-p^2)$。若 $H$ 独立均匀，预算内概率 $rho=2(q-0.75)$。在看不到高度且不能从其他途径重建时，以概率 $r$ 猜预算内，正确率为 $r rho+(1-r)(1-rho)$。它关于 $r$ 线性，最优值为 $max(rho,1-rho)$。
#tbl((1fr,1fr,1.5fr),[阈值],[预算内概率],[最优盲猜正确率],[0.90],[30%],[70%],[1.00],[50%],[50%],[1.10],[70%],[70%])
#sec[怎样避免结论失效]
即使屏蔽读出，若保留历史动作，取绝对值就能恢复高度。A、C 共用首步策略。预算头输入限制为题面、方向和一个可开关的高度槽。关掉高度时，第四列从训练到推理都恒为零。
#sec[风险差与实验差]
理想对数损失的最小风险差为条件互信息。准确率改变不能直接解释为互信息。实际模型的首高度集中在中间，理想均匀分布的上界也不能直接套到生成分布上。
#src[参见报告第 5 页。]
#pagehead[现场讲义　/　6–10 分钟][高度反馈提高了 36.35 个百分点]
#tbl((1.45fr,1fr,1fr,1fr),
[模型],[答案正确],[整链合法],[联合成功],
[A 高度关闭],[100%],[62.83%],[62.83%],
[B 全离散],[99.85%],[99.59%],[99.44%],
[C 高度开放],[100%],[99.18%],[99.18%])
#sec[怎样训练]
第一步用视觉语言模型抽方向，连续分支用十步流积分生成高度。随后同高模板沿用已生成数值。预算分类、停止和长度分别训练。B 用整数高度类别训练，答案也输出整数词。图像只含公开几何，不能从中看到答案。
#sec[怎样验证]
每组 4,608 次生成，32 个独立母题。A 和 C 首步逐样本完全相同。切换高度后 1,699 条转好，24 条转差。B 多通过 12 条。此结果支持高度信息的作用，连续与离散的优劣仍未定论。
#aside[值得展示的失败][C 的 38 条失败都集中在距预算阈值不超过 0.02 的区域。g9761-2 还差约 0.000842 就到阈值，C 多报了一处检查点。]
#src[现场可用 evaluate_neural_course.py 的单题入口复现。]
#pagehead[现场讲义　/　10–15 分钟][从离线预测到原生模拟器]
#sec[为什么要做第二种验证]
原生 Reacher-v5 自录 96 条轨迹，每个初态有两种肘部指令。共 3,072 帧。网络分两阶段从零训练，总计 42,960 个参数。测试窗口的高层技能匹配为 93.55%，首批 16 个回合末端到达却是 0 次。
#sec[新初态上的受控比较]
#tbl((2.2fr,1.1fr,1.4fr),
[设置],[联合到达],[平均末距，毫米],
[每两步更新流动作],[0 / 32],[164.24],
[每步更新流动作],[0 / 32],[178.84],
[预测技能与学习反馈],[32 / 32],[1.26],
[反馈混入 10% 流动作],[32 / 32],[1.48])
纠偏控制器从训练集末态学习目标角度，再用当前角差和角速度调整。它有额外监督和几何先验。执行时使用模型生成的技能，没有再调用示范控制器。四组共用 16 个新初态。
#aside[结论][提升来自这套闭环设计。纯流策略尚不稳定，现有样本也没有表明加入流动作后优于单独使用反馈。]
#src[课内几何评分与机器人扩展分开。AI 参与代码、研究设计、实验和材料草拟。]
#pagehead[讨论　/　预留 5 分钟][哪些结论可以被反驳？]
#sec[是否泄漏了真实链长？]
推理只接受公开题面和随机种子。停止头从当前技能分类。把停止参数固定为不停止，四步后没有答案，评测保留失败。模板限定语法和同高关系，因此也不能声称模型发明了整套规则。
#sec[高成功率能否说明已经学会均匀多解？]
不能。C 在所有题目与训练种子组合中均生成了上下两类合法路线，但五个等宽高度箱分别有 621、1153、1333、924、577 条，中央过密。
#sec[是否学到了可迁移的机器人视觉？]
交换方向指令影响了 128 个探测窗口中的 127 个技能，关相机只影响其中 3 个技能。原生状态包含目标位置，这些干预只能表明输入敏感性，无法证明视觉充分或必要。
#sec[和完整的机器人基础模型有多近？]
复用了高低层条件生成、动作词辅助监督和带时间调制的连续专家。短语词表、网络规模、数据范围和反馈控制器都是课程版设计。没有跨机器人或真机证据。
#src[详情可查数据流报告以及原始预测和评分文件。]
