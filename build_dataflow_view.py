"""Build a self-contained HTML inspection page from saved predictions, metrics and MuJoCo traces."""

import csv
import json
from html import escape

from monitor_network import summarize_stage
from src.experiment_io import ROOT, lines, read


def route_card(tag, raw, score, question):
    """Render the path actually decoded by model tag, alongside its independent verdict and length
    error.
    """
    steps = raw["prediction"]["steps"]
    px = question["p"]
    y = steps[0]["y"]
    # World coordinates include both endpoints. The recipe fixes x and the network supplies y.
    points = (
        [(-1 - px, 0)]
        + [
            ({"UP": -1, "DOWN": -1, "OVER": 0, "WITHIN": 1, "EXIT": 1}[s["op"]], s["y"])
            for s in steps
        ]
        + [(1 + px, 0)]
    )
    # SVG y increases downward. This scale keeps distances equal on the two axes.
    xy = [(220 + 87 * a, 126 - 87 * b) for a, b in points]
    path = " ".join(f"{u:.3f},{v:.3f}" for u, v in xy)
    circles = "".join(f'<circle cx="{u}" cy="{v}" r="5"/>' for u, v in xy)
    color = "#007164" if score["joint"] else "#ab431c"
    status = "整链通过" if score["joint"] else "首错 " + str(score["first_error"])
    label = "遮住高度" if tag == "A" else "传入高度"
    timeline = " → ".join(s["op"] + (" · STOP" if s["stop"] else "") for s in steps)
    return f"""<section class="card"><div class="row"><b>{tag}　{label}</b><strong style="color:{color}">{status}</strong></div>
    <svg viewBox="0 0 440 252" role="img" aria-label="同高路径示意，黑色方块为障碍">
    <path d="M10 126H430" stroke="#cfdbdf" stroke-dasharray="5 4"/>
    <rect x="176.5" y="82.5" width="87" height="87" rx="1" fill="#233d50"/>
    <text x="220" y="131" fill="white" text-anchor="middle" font-size="14">障碍</text>
    <polyline points="{path}" fill="none" stroke="{color}" stroke-width="3.6"/><g fill="{color}">{circles}</g>
    <g text-anchor="middle" fill="#345266"><text x="{xy[0][0]}" y="150">S</text><text x="{xy[-1][0]}" y="150">G</text></g></svg>
    <b>{timeline}</b><p>纵坐标 {y:+.6f}　·　应选 {score["target"]}</p>
    <p>真实长度 {score["length"]:.6f}　·　预测 {raw["prediction"]["answer"]:.6f}</p></section>"""


def paired_examples():
    """Pair A and C by sampling seed so both panels start from the same question and first
    waypoint.
    """
    tasks = {t["id"]: t for t in lines(ROOT / "data/manifest.jsonl")}
    data = {
        (tag, d): {r["seed"]: r for r in lines(ROOT / d / f"net_test_{tag}_17.jsonl")}
        for tag in "AC"
        for d in ("outputs", "results")
    }
    blocks = []
    buttons = []
    for i, (seed, title) in enumerate(
        [(1123476, "C 修正了分支"), (1124604, "C 在边界出错"), (1123468, "两组都通过")]
    ):
        q = tasks[data["C", "outputs"][seed]["id"]]
        links = "".join(
            route_card(tag, data[tag, "outputs"][seed], data[tag, "results"][seed], q)
            for tag in "AC"
        )
        buttons.append(f'<label for="t{i}">{title}</label>')
        blocks.append(f"""<article id="case{i}"><p>题目 {q["id"]}　·　p = {q["p"]}　·　预算 {q["budget"]:.6f}　·　训练种子 17　·　采样种子 {seed}</p>
        <div class="pair">{links}</div></article>""")
    inputs = "".join(
        f'<input type="radio" name="examples" id="t{i}" ' + ("checked" if i == 0 else "") + ">"
        for i in range(3)
    )
    return inputs + "<nav>" + "".join(buttons) + "</nav>" + "".join(blocks)


def curves():
    """Plot measured distance in millimetres against simulator step for four policies on one
    reset.
    """
    tags = ["flow_two", "flow_one", "feedback", "feedback_flow"]
    col = ["#9c4929", "#cf8212", "#007164", "#6c5ea5"]
    names = ["两步一采样", "每步采样", "技能加反馈", "反馈混合流"]
    report = read(ROOT / "results/reacher_compare.json")
    curves, legend = [], []
    for k, (tag, c, name) in enumerate(zip(tags, col, names)):
        row = next(
            v
            for v in lines(ROOT / f"outputs/reacher_{tag}.jsonl")
            if v["seed"] == 9200 and v["prompt"] == "elbow+"
        )
        xy = " ".join(f"{55 + 22 * t['step']},{260 - 800 * t['meters']:.3f}" for t in row["trace"])
        dash = 'stroke-dasharray="6 5"' if k == 3 else ""
        curves.append(f'<polyline points="{xy}" fill="none" stroke="{c}" stroke-width="3" {dash}/>')
        legend.append(
            f'<div><b style="color:{c}">{name}</b><br>本例 {row["final_m"] * 1000:.2f} mm<br>共 {report[tag]["joint"]}/32 通过</div>'
        )
    ticks = "".join(
        f'<path d="M55 {260 - 0.8 * h}h710" stroke="#d9e4e4"/><text x="45" y="{265 - 0.8 * h}" text-anchor="end">{h}</text>'
        for h in (0, 100, 200, 300)
    )
    steps = "".join(
        f'<text x="{55 + 22 * i}" y="287" text-anchor="middle">{i}</text>'
        for i in (0, 8, 16, 24, 32)
    )
    return f"""<div class="card"><p>初态 9200　·　elbow+　·　纵轴为距离（mm），横轴为仿真步数</p>
    <svg viewBox="0 0 800 300" role="img" aria-label="四种策略在原生 Reacher 上的距离变化">
    <g fill="#526875" font-size="15">{ticks}{steps}</g>
    <path d="M55 236h710" stroke="#69818b" stroke-dasharray="5 4"/><text x="60" y="228" fill="#456273" font-size="15">30 mm</text>
    {"".join(curves)}</svg><div class="legend">{"".join(legend)}</div></div>"""


def build():
    """Require all eight checks to pass before embedding their values in an offline HTML snapshot."""
    checks = read(ROOT / "results/dataflow_all.json")
    if len(checks) != 8 or any(v["status"] != "PASS" for v in checks.values()):
        raise ValueError("先完成八段检查")
    flow = ""
    for i, (name, item) in enumerate(checks.items(), 1):
        msg = escape(summarize_stage(name, item["values"]))
        payload = escape(json.dumps(item["values"], ensure_ascii=False, indent=2))
        flow += f"<details><summary><b>0{i}　{escape(name)}</b>　{msg}</summary><pre>{payload}</pre></details>"
    with (ROOT / "results/net_summary.csv").open(encoding="utf8") as f:
        groups = [r for r in csv.DictReader(f) if r["split"] == "test" and r["subset"] == "all"]
    metrics = "".join(
        f"<div><b>{r['setting']}　{100 * float(r['joint']):.2f}%</b>　{r['joint_n']} / {r['n']}</div>"
        for r in groups
    )
    page = (
        """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Mini_PI · 数据流验收</title><style>
    *{box-sizing:border-box}body{margin:0;background:#f3f7f7;color:#193348;font:16px/1.65 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif}
    main{max-width:1010px;margin:auto;padding:32px 24px 80px}a{color:#00665e}header,.row,nav,.legend,.pair,.metrics{display:flex;align-items:center;gap:14px;justify-content:space-between;flex-wrap:wrap}
    h1,h2{line-height:1.3;margin:32px 0 12px}h1{font-size:clamp(25px,4vw,39px)}h2{font-size:24px}
    p,header,small{color:#4a6473}p{margin:10px 0 16px}header{font-size:14px}header b{letter-spacing:2px}
    nav{justify-content:start;gap:6px}label{cursor:pointer;padding:7px 14px;font-size:15px;border:1px solid #c3d8d9;border-radius:20px}
    input{position:absolute;opacity:0}article{display:none}#t0:checked~#case0,#t1:checked~#case1,#t2:checked~#case2{display:block}
    #t0:checked~nav label[for=t0],#t1:checked~nav label[for=t1],#t2:checked~nav label[for=t2]{background:#00665e;color:white}
    input:focus-visible~nav{outline:2px solid #23609a}.card,details{border:1px solid #d5e2e3;padding:20px;background:white;border-radius:13px}
    .pair{align-items:stretch}.pair section{flex:1 1 345px}.card p,.legend{font-size:14px}.card p:last-child{margin:0}svg{width:100%;display:block;margin:8px auto 14px}
    .metrics{border-block:1px solid #bed6d6;padding:13px 0;margin:18px 0}.metrics b,summary b{color:#00665e}
    details{margin:7px 0;padding:12px 16px}summary{cursor:pointer;font-size:15px}pre{overflow:auto;background:#edf4f4;padding:12px;max-height:440px;font-size:13px}
    .legend>div{flex:1 1 135px}footer{margin-top:26px;font-size:14px}
    </style><main><header><b>MINI_PI　/　神经实验</b><span><a href="report.pdf">完整报告</a>　<a href="README.zh-CN.md">复现说明</a></span></header>
    <h1>算对了长度，为什么整条链还会错？</h1><p>选择一对真实预测。两组沿同一高度绕障，额外插入共线检查点不改变总长度。预算够时应直接停止，超出才需要中间点。</p>
    """
        + paired_examples()
        + f"""
    <div class="metrics">{metrics}</div><p>上表为整链与答案的联合成功率。B 使用离散网格。A 和 C 共享方向与高度网络，C 可以读到本次高度。训练和测试使用分离的母题。</p>
    <h2>逐段检查实际数据流</h2><p>展开每一项查看数值。此处展示验收快照，双击同目录的「run_checks.command」可重新检查。</p>{flow}
    <h2>仿真里，末端能留在目标附近吗？</h2><p>原生 MuJoCo Reacher 的独立扩展。四组使用相同初态与指令，末步同时检查距离和肘部方向。只画执行后真正记录的点。</p>{curves()}
    <p>两条反馈曲线几乎重合。反馈控制器额外使用了训练轨迹的终态监督与关节结构，混合 10% 流动作没有提高通过率。</p>
    <footer><a href="results/net_summary.csv">分组指标</a>　<a href="results/dataflow_all.json">八段原始检查</a>　<a href="results/reacher_compare.json">四组闭环汇总</a></footer></main></html>"""
    )
    (ROOT / "dataflow_inspector.html").write_text(page, encoding="utf8")


if __name__ == "__main__":
    build()
