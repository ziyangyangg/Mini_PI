"""Run numerical checks for eight stages and write a checkpoint after each stage."""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from evaluate_neural_course import load_group, signature
from mini_pi.autodiff import Value, inference, np
from mini_pi.course_chain import CourseChainModel, Experiment
from mini_pi.episode_data import annotate_episode, fit_statistics, tokenize_text
from mini_pi.independent_evaluation import check_course_chain
from mini_pi.layers.activation_functions import gelu, masked_softmax, silu
from mini_pi.layers.attention_mask import (
    ACTION_READ,
    FAST_READ,
    SUBTASK_READ,
    Stream,
    segment_mask,
)
from mini_pi.layers.linear_and_embedding import embedding, linear
from mini_pi.layers.normalization_and_regularization import (
    dropout,
    layer_norm,
)
from mini_pi.layers.position_and_time import rotate_query_key
from mini_pi.mini_pi_policy import MiniPi, MiniPiConfig
from mini_pi.neural_route import sample_route
from mini_pi.tensor_contracts import Tokens
from mini_pi.training_loop import AdamW, Stage, load_checkpoint, save_checkpoint
from src.experiment_io import ROOT, frozen, lines, read, schedule
from src.route_task import Problem
from train_reacher import CONFIG, all_windows, batch, read_split
from verify_experiment import alternative


def require(test, message):
    """Raise an explicit failure even if the interpreter has disabled ordinary assertions."""
    if not test:
        raise AssertionError(message)


def sample(n=6):
    """Select a fixed training batch spanning both elbow directions and padded skill boundaries."""
    episodes = list(read_split("train"))
    stats = fit_statistics([e for e, _ in episodes])
    w = all_windows(episodes[:2], stats, MiniPiConfig(**CONFIG["base"]))
    return batch(w, [0, 1, 26, 31, 32, 63][:n])


def data_check():
    """Validate reset isolation, event labels, observation timing and action masks against raw
    episodes.
    """
    groups, counts, windows = {}, {}, {}
    for split in ("train", "validation", "test"):
        data = list(read_split(split))
        if split == "train":
            stats = fit_statistics([e for e, _ in data])
        counts[split] = len(data)
        total = 0
        for episode, segments in data:
            require(groups.setdefault(episode.group_id, split) == split, "同源泄漏")
            require(
                episode.rgb.shape == (32, 1, 32, 32, 3)
                and episode.rgb.dtype == np.uint8
                and episode.rgb.std() > 1,
                "相机数据异常",
            )
            require(np.allclose(np.diff(episode.time_seconds), 0.02), "采样时间戳错位")
            require(segments == annotate_episode(episode), "标注不可复现")
            rows = all_windows([(episode, segments)], stats, MiniPiConfig(**CONFIG["base"]))
            for t, window in enumerate(rows):
                end = next(s.end for s in segments if s.start <= t < s.end)
                valid_rows = min(4, end - t)
                require(
                    window.time_valid.sum() == valid_rows
                    and np.all(window.actions[0, valid_rows:] == 0),
                    "窗口跨段",
                )
                require(
                    np.array_equal(window.question.observation.rgb[0], episode.rgb[t]), "未来帧错位"
                )
                total += 1
        windows[split] = total
    require(len(groups) == 48 and sum(counts.values()) == 96, "采集分组数量错误")
    return dict(
        groups=len(groups),
        episodes=counts,
        windows=windows,
        frame_hz=50,
        camera=[1, 32, 32, 3],
        state=10,
        action=[4, 2],
    )


def grad_check():
    """Compare the custom backward pass with central differences, including repeated token
    indices.
    """
    rng = np.random.default_rng(34)
    x = Value(rng.normal(size=(4, 3)), True)
    w = Value(rng.normal(size=(3, 3)), True)
    # The repeated first ID checks that lookup gradients accumulate instead of overwriting each
    # other.
    token_ids = np.array([0, 0, 3])

    def objective():
        """Combine the tested neural operations into a scalar whose derivatives can be recomputed
        numerically.
        """
        z = layer_norm(linear(embedding(token_ids, x), w), 1.0, 0.0)
        return (gelu(z) * silu(z)).mean()

    objective().backward()
    errors = []
    for v in (x, w):
        for ix in np.ndindex(v.shape):
            a = v.data[ix]
            v.data[ix] = a + 1e-5
            plus = objective().data
            v.data[ix] = a - 1e-5
            minus = objective().data
            v.data[ix] = a
            # Central differences use a perturbation of 1e-5 in each direction and restore the
            # original weight.
            errors.append(abs((plus - minus) / 2e-5 - v.grad[ix]))
    require(max(errors) < 1e-6, "算子梯度错误")
    require(
        np.array_equal(dropout(x, 0.4, True, 7).data, dropout(x, 0.4, True, 7).data), "失活种子错误"
    )
    require(dropout(x, 0.4, False, 7) is x, "推理仍在失活")
    return dict(
        parameters=len(errors),
        max_abs=float(max(errors)),
        unused_word_grad=float(abs(x.grad[1]).max()),
    )


def attention_check():
    """Check causality, padding, query permissions, cached tensor shapes and rotary norm
    preservation.
    """
    m, _, _, _ = load_checkpoint(ROOT / "weights/reacher_posttrain.npz")
    w = sample()
    q = w.question
    p = m.cache_prefix(q.observation, q.goal)
    txt = Tokens(np.array([[5, 6, 7]] * 6), np.ones((6, 3), bool))
    a = m.vlm.teacher_logits(p, txt, SUBTASK_READ)
    txt.ids[:, 1:] = 8
    b = m.vlm.teacher_logits(p, txt, SUBTASK_READ)
    delta = float(np.max(abs(a.data[:, :2] - b.data[:, :2])))
    require(delta < 1e-7 and np.max(abs(a.data[:, 2] - b.data[:, 2])) > 1e-5, "右移或因果掩码错误")
    scores = Value(np.array([[1e3, -1e3, 3.0]]), True)
    prob = masked_softmax(scores, False)
    prob.sum().backward()
    require(not prob.data.any() and not scores.grad.any(), "全屏蔽出现非零值")
    for plan in [SUBTASK_READ, FAST_READ, ACTION_READ]:
        v = np.array([[1, 1, 0], [1, 1, 1]], bool)
        pv = np.array([[1, 0], [1, 1]], bool)
        from mini_pi.route_dynamics import Values

        kv = np.concatenate([pv, v], axis=1)
        ref = plan.materialize(
            Values(v.shape, tuple(v.astype(int).ravel().tolist())),
            Values(kv.shape, tuple(kv.astype(int).ravel().tolist())),
            key_streams=(Stream.PREFIX,) * 2 + (plan.query,) * 3,
        )
        require(
            np.array_equal(segment_mask(plan, v, pv), np.reshape(ref.data, ref.shape)),
            "两种掩码不一致",
        )
    obs = replace(q.observation, camera_valid=np.zeros((6, 1), bool))
    p0 = m.cache_prefix(obs, q.goal)
    p1 = m.cache_prefix(replace(obs, rgb=255 - obs.rgb), q.goal)
    require(np.array_equal(p0.hidden.data, p1.hidden.data), "屏蔽相机仍能影响结果")
    raw = np.random.default_rng(6).normal(size=(2, 3, 2, 8))
    rot = rotate_query_key(raw, np.array([[0, 1, 2]] * 2)).data
    error = float(abs(np.linalg.norm(raw, axis=-1) - np.linalg.norm(rot, axis=-1)).max())
    require(error < 1e-5, "旋转破坏长度")
    return dict(
        prefix=p.hidden.shape,
        kv=p.layers[0].key.shape,
        future_delta=delta,
        rope_error=error,
        masked_prob_sum=float(prob.data.sum()),
        layers=len(p.layers),
    )


def flow_check():
    """Test action coding, interpolation direction, inactive entries and prefix reuse over the
    Euler steps.
    """
    m, _, _, _ = load_checkpoint(ROOT / "weights/reacher_posttrain.npz")
    w = sample()
    obs = w.question.observation
    ok = w.time_valid[:, :, None] & obs.control_valid[:, None, :]
    tokens = m.fast.encode(w.actions, w.time_valid, obs.control_valid)
    recovered = m.fast.decode(tokens)
    err = float(abs(recovered - w.actions)[ok].max())
    require(err < 0.06, "压缩误差过大")
    pair = m.flow.training_pair(w.actions, w.time_valid, obs.control_valid, 9)
    changed = np.where(ok, w.actions, 777.0)
    bad = m.flow.training_pair(changed, w.time_valid, obs.control_valid, 9)
    require(
        np.array_equal(pair.noisy, bad.noisy)
        and np.array_equal(m.fast.encode(changed, w.time_valid, obs.control_valid).ids, tokens.ids),
        "填充位置泄漏",
    )
    data = pair.noisy - pair.time[:, None, None] * pair.target_velocity
    delta = float(abs(data - w.actions)[ok].max())
    require(delta < 1e-6, "插值与速度不一致")
    with (
        inference(),
        patch.object(m.fast, "encode", side_effect=AssertionError("推理读入教师")),
        patch.object(m.vlm, "teacher_logits", side_effect=AssertionError("推理读入标签")),
        patch.object(m.expert, "velocity", wraps=m.expert.velocity) as calls,
    ):
        out = m.decide(w.question, 89)
        caches = {id(c.args[0]) for c in calls.call_args_list}
        require(len(caches) == 1 and calls.call_count == m.config.flow_steps, "积分重复编码")
    require(out.actions.shape == w.actions.shape and np.isfinite(out.actions).all(), "动作异常")
    return dict(
        noisy=pair.noisy.shape,
        fast=tokens.ids.shape,
        max_codec_error=err,
        interpolation_error=delta,
        velocity_calls=calls.call_count,
        caches=len(caches),
        action=out.actions.shape,
    )


def training_check():
    """Track velocity gradients into the backbone and compare updates before and after a
    checkpoint round trip.
    """
    w = sample()
    m = MiniPi(MiniPiConfig(**CONFIG["base"]))
    m.initialize(Stage.PRETRAIN, 123)
    opt = AdamW(0.001, 0.01)
    loss = m.compute_loss(w, Stage.PRETRAIN, 34)
    require(loss.flow is None and not hasattr(m.expert, "blocks"), "预训练误用连续专家")
    opt.backward(loss.total)
    opt.step(m, Stage.PRETRAIN)
    old = {k: v.data.copy() for k, v in m.named_parameters(Stage.PRETRAIN).items()}
    m.initialize(Stage.POSTTRAIN, 123)
    require(
        all(np.array_equal(old[k], v.data) for k, v in m.named_parameters(Stage.PRETRAIN).items()),
        "阶段切换覆盖主干",
    )
    opt.zero_grad(m)
    flow = m.compute_loss(w, Stage.POSTTRAIN, 35).flow
    flow.backward()
    parameters = m.named_parameters(Stage.POSTTRAIN)
    grads = {
        k: float(np.linalg.norm(parameters[k].grad))
        for k in [
            "vision.patch",
            "language.0.k",
            "language.words",
            "expert.time1",
            "expert.0.q",
            "expert.out",
        ]
    }
    require(all(0 < v < 1e5 for v in grads.values()), "动作梯度断开")
    require(parameters["language.codes"].grad is None, "流与压缩标签发生串线")
    opt.step(m, Stage.POSTTRAIN)
    with tempfile.TemporaryDirectory() as folder:
        dest = str(Path(folder) / "roundtrip.npz")
        save_checkpoint(dest, m, opt, Stage.POSTTRAIN, 2)
        m2, opt2, stage, step = load_checkpoint(dest)
        for model, optimizer in ((m, opt), (m2, opt2)):
            optimizer.zero_grad(model)
            optimizer.backward(model.compute_loss(w, stage, 36).total)
            optimizer.step(model, stage)
        diff = max(
            float(np.max(abs(wt.data - m2.parameters.items[k].data)))
            for k, wt in parameters.items()
        )
        require(step == 2 and diff == 0, "训练状态未恢复")
    return dict(
        pretrain=len(old),
        posttrain=len(parameters),
        velocity_grad_norms=grads,
        optimizer_reload_delta=diff,
    )


def route_check():
    """Intervene on height and stopping, disallow teacher calls and pair decoded first waypoints
    across A and C.
    """
    p, b = np.ones(16), np.full(16, 4.83)
    sampled = {}
    details = {}
    for tag in "ABC":
        m, heads = load_group(tag, 17)
        model = CourseChainModel(m, route_heads=heads)
        # Fix the question and direction, changing only the supplied height from 0.8 to 1.2.
        high = heads.budget(p[:2], b[:2], np.ones(2), np.array([0.8, 1.2])).data[:, 0]
        if tag == "A":
            require(high[0] == high[1], "A 仍读高度")
        if tag == "C":
            require(high[0] > 0 > high[1], "C 高度干预未翻转")
        with (
            patch.object(m.vlm, "teacher_logits", side_effect=AssertionError("读取教师")),
            patch.object(m.fast, "encode", side_effect=AssertionError("调用训练编码")),
        ):
            preds, calls = sample_route(m, heads, p, b, range(16))
            q = Problem(1.0, 4.83).question()
            chain = model.generate(q, Experiment(tag), 428)
        require(
            check_course_chain(q, chain, 0.0, calls, discrete=tag == "B").parsed, "原生链解析失败"
        )
        require(calls == (0 if tag == "B" else 10), "采样预算错误")
        if tag == "B":
            require(
                all(
                    type(s["y"]) is int and type(s["result"][1]) is int
                    for r in preds
                    for s in r["steps"]
                ),
                "离散组使用连续变量",
            )
        sampled[tag] = [s["steps"][0] for s in preds]
        details[tag] = dict(
            scores=high.tolist(), calls=calls, lengths=sorted(set(len(s["steps"]) for s in preds))
        )
        heads.params.items["stop.out"].data.fill(0.0)
        heads.params.items["stop.base"].data.fill(-10.0)
        censored, _ = sample_route(m, heads, p[:1], b[:1], [84])
        require(len(censored[0]["steps"]) == 4 and censored[0]["answer"] is None, "超限伪造答案")
    require(sampled["A"] == sampled["C"], "配对随机数不一致")
    return details


def semantic_check():
    """Independently recompute semantics and verify the identity and order of all persisted neural
    records.
    """
    cfg, tasks, version = frozen()
    count, ids = 0, {}
    for split in ("validation", "test"):
        for seed in cfg["train_seeds"]:
            first = {}
            plan = list(schedule(tasks, cfg, split, seed))
            for tag in "ABC":
                name = f"net_{split}_{tag}_{seed}.jsonl"
                raw, score = [lines(ROOT / d / name) for d in ("outputs", "results")]
                sig = signature(tag, seed)
                require(len(raw) == len(score) == len(plan), "分母异常")
                first[tag] = []
                for (t, j, s), r, v in zip(plan, raw, score):
                    require(
                        (r["id"], r["draw"], r["seed"], r["freeze"], r["weights"])
                        == (t["id"], j, s, version, sig),
                        "版本或题目不符",
                    )
                    require(
                        all(r[k] == v[k] for k in ("id", "draw", "seed", "training", "setting")),
                        "评分与预测错行",
                    )
                    valid, error = alternative(t, r["prediction"], tag == "B")
                    require(
                        v["parsed"]
                        and v["chain_ok"] == valid
                        and abs(v["error"] - error) < 1e-10
                        and v["joint"] == (valid and error <= 0.01 + 1e-12),
                        "独立检查分歧",
                    )
                    first[tag].append(r["prediction"]["steps"][0])
                    count += 1
                    if split == "test" and tag == "C":
                        case = v["first_error"] or "success"
                        if case not in ids:
                            ids[case] = dict(
                                p=t["p"],
                                b=t["budget"],
                                id=r["id"],
                                draw=j,
                                seed=s,
                                training=seed,
                                pred=r["prediction"],
                                error=error,
                            )
            require(first["A"] == first["C"], "首航点逐样本不一致")
    return dict(records=count, mismatches=0, examples=ids)


def robot_check():
    """Perturb one modality at a time with fixed noise and recheck terminal success from saved
    rollout traces.
    """
    policy, _, _, _ = load_checkpoint(ROOT / "weights/reacher_posttrain.npz")
    stats = fit_statistics([e for e, _ in read_split("train")])
    windows = all_windows(read_split("test"), stats, policy.config)
    windows_sample = batch(windows, [i for i in range(0, len(windows), 4)])
    question = windows_sample.question
    blank = replace(
        question,
        observation=replace(
            question.observation, camera_valid=np.zeros_like(question.observation.camera_valid)
        ),
    )
    no_state = replace(
        question,
        observation=replace(
            question.observation, state_valid=np.zeros_like(question.observation.state_valid)
        ),
    )
    flip = replace(
        question,
        goal=tokenize_text(["elbow-" if i == 3 else "elbow+" for i in question.goal.ids[:, 0]], 2),
    )
    with inference():
        base = policy.decide(question, seed=734)
        changes = {}
        for label, query in (
            ("camera_off", blank),
            ("state_off", no_state),
            ("swap_instruction", flip),
        ):
            other = policy.decide(query, seed=734)
            changes[label] = dict(
                skill_changes=int((other.subtask.ids[:, 0] != base.subtask.ids[:, 0]).sum()),
                action_mae=float(np.abs(base.actions - other.actions).mean()),
            )
    report = read(ROOT / "results/reacher_compare.json")
    # All four controller logs must contain the same ordered list of initial states and prompts.
    expected = None
    for g in ("flow_two", "flow_one", "feedback", "feedback_flow"):
        rows = lines(ROOT / f"outputs/reacher_{g}.jsonl")
        keys = [(r["seed"], r["prompt"]) for r in rows]
        if expected is None:
            expected = keys
        require(keys == expected and len(set(keys)) == 32, "组合或顺序错误")
        success = sum(r["trace"][-1]["meters"] <= 0.03 and r["trace"][-1]["elbow"] for r in rows)
        require(
            success == report[g]["joint"] and all(r["trace"][-1]["step"] == 32 for r in rows),
            "模拟终态不一致",
        )
    return dict(
        samples=len(windows_sample.actions), interventions=changes, verified_closed_loop=128
    )


STAGES = [
    ("data", data_check),
    ("gradients", grad_check),
    ("attention", attention_check),
    ("flow", flow_check),
    ("training", training_check),
    ("chain", route_check),
    ("scoring", semantic_check),
    ("robot", robot_check),
]


def summarize_stage(name, values):
    """Format the observations of one completed stage for the local console."""
    v = values
    if name == "data":
        return f"分组与切窗 · {v['groups']} 组 · 训练 {v['windows']['train']} 窗 · 图像 {v['camera']} · 动作 {v['action']}"
    if name == "gradients":
        return f"手写反传 · {v['parameters']} 个差分检查 · 最大绝对差 {v['max_abs']:.2e}"
    if name == "attention":
        return f"注意力 · 前缀 {v['prefix']} · 键值 {v['kv']} · 未来扰动 {v['future_delta']:.2g}"
    if name == "flow":
        return (
            f"动作流 · 编码 {v['fast']} · {v['velocity_calls']} 次速度求值共用 {v['caches']} 份缓存"
        )
    if name == "training":
        return f"训练恢复 · 视觉梯度范数 {v['velocity_grad_norms']['vision.patch']:.5g} · 重载后参数差 {v['optimizer_reload_delta']:.3g}"
    if name == "chain":
        return "预算决策 · 高度从 0.8 变为 1.2 · " + " · ".join(
            f"{k} 分数 {v[k]['scores'][0]:.3f} → {v[k]['scores'][1]:.3f}" for k in ("A", "C")
        )
    if name == "scoring":
        return f"独立核算 · {v['records']:,} 条预测 · {v['mismatches']} 处分歧"
    return f"原生仿真记录 · {v['verified_closed_loop']} 个闭环回合 · 改指令后技能变化 {v['interventions']['swap_instruction']['skill_changes']}/{v['samples']}"


def run(only=None, output_dir=None):
    """Run one named check or the entire ordered suite, preserving the failing stage and its
    error.
    """
    # The launcher keeps local timings in runs/ so a check leaves tracked results intact.
    folder = Path(output_dir) if output_dir else ROOT / "results"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / ("dataflow_" + (only or "all") + ".json")
    log = {}
    for name, probe in STAGES:
        if only and only != name:
            continue
        start = time.perf_counter()
        try:
            log[name] = dict(status="PASS", values=probe())
        except Exception as exc:
            log[name] = dict(status="FAIL", reason=str(exc))
            raise
        finally:
            log[name]["seconds"] = time.perf_counter() - start
            path.write_text(json.dumps(log, indent=2, ensure_ascii=False, allow_nan=False))
            summary = (
                summarize_stage(name, log[name]["values"])
                if "values" in log[name]
                else log[name]["reason"]
            )
            print(name, log[name]["status"], summary, flush=True)
    return log


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="检查每段数据流")
    parser.add_argument("--stage", choices=[k for k, _ in STAGES])
    parser.add_argument("--output-dir", type=Path, help="Where to save this run's check results")
    options = parser.parse_args()
    run(options.stage, options.output_dir)
