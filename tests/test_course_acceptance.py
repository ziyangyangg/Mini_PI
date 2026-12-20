"""Test the independent route checker and the fitted reference models on frozen course inputs."""

import ast
import unittest
from copy import deepcopy
from dataclasses import replace
from math import hypot
from unittest.mock import patch

from mini_pi.course_chain import Experiment, visible_step
from mini_pi.independent_evaluation import check_course_chain, summarize
from mini_pi.latent_dynamics import LatentContext
from mini_pi.layers.attention_mask import (
    ACTION_READ,
    FAST_READ,
    PREFIX_READ,
    SUBTASK_READ,
    Stream,
)
from mini_pi.route_checker import check_route, hits_box
from mini_pi.route_dynamics import DOWN, OVER, UP, WITHIN, row, word
from route_feedback_demo import problem, score_route, train_route_model
from src.course_model import FittedPlanner, noise
from src.experiment import load_model
from src.experiment_io import ROOT, digest, frozen, lines, read, schedule
from src.prepare_demonstrations import reference
from src.route_task import Problem
from src.score_predictions import evaluate_rows, index_records
from src.support_repair import constrain_first_law


class CheckerTests(unittest.TestCase):
    """Exercise valid alternate solutions and deliberately malformed or inconsistent predictions."""

    def setUp(self):
        """Prepare a known route with a deterministic first waypoint and budget."""
        self.p = Problem(1, 2 + 2 * hypot(1, 1))
        self.short = reference(self.p, -1, 0.85)
        self.long = reference(self.p, 1, 1.15)

    def check(self, record):
        """Apply the geometry checker to the current example with any requested overrides."""
        return check_route(self.p.p, self.p.budget, record)

    def test_both_modes_and_tie(self):
        """Accept either legal direction and assign a cost equal to the budget to WITHIN."""
        for sign in (-1, 1):
            for h in (0.75, 0.85, 1.0, 1.15, 1.25):
                result = self.check(reference(self.p, sign, h))
                self.assertTrue(result["joint"])
                self.assertEqual(result["target"], "WITHIN" if h <= 1 else "OVER")

    def test_malformed(self):
        """Reject malformed predictions while retaining an explicit record of their failure."""
        for record in (
            None,
            {},
            [],
            dict(steps=[], answer=2),
            dict(steps=self.long["steps"] * 2, answer=4),
        ):
            self.assertFalse(self.check(record)["parsed"])
        for field, value in (
            ("stop", 0),
            ("op", []),
            ("valid", 0),
            ("y", True),
            ("y", 10**1000),
            ("y", float("nan")),
            ("result", []),
            ("result", [1, float("inf")]),
        ):
            record = deepcopy(self.short)
            record["steps"][0][field] = value
            self.assertFalse(self.check(record)["parsed"])
        self.assertFalse(check_route(1, 4.83, self.long, discrete=True)["parsed"])

    def test_physics_and_terminal(self):
        """Reject incorrect motion, false readouts, wrong branches and invalid terminal behavior."""
        for k, field, value, error in [
            (0, "op", "DOWN", "sign"),
            (0, "y", 0.7, "range"),
            (0, "result", [1.1, 1.1], "readout"),
            (1, "y", 1.22, "join"),
            (0, "stop", True, "early_stop"),
            (2, "stop", False, "missed_stop"),
            (1, "op", "WITHIN", "budget"),
            (2, "op", "OVER", "order"),
        ]:
            pred = deepcopy(self.long)
            pred["steps"][k][field] = value
            self.assertEqual(self.check(pred)["first_error"], error)
        pred = deepcopy(self.long)
        pred["steps"].pop()
        self.assertEqual(self.check(pred)["first_error"], "incomplete")

    def test_contact_is_failure(self):
        """Treat obstacle boundary contact as a collision even if the segment never crosses the
        interior.
        """
        for a, b in [
            ((-1, 0.5), (1, 0.5)),
            ((-2, 2), (2, -2)),
            ((-0.5, 0.5), (-0.5, 0.5)),
            ((-1, 0), (0, 1)),
        ]:
            self.assertTrue(hits_box(a, b))
        self.assertFalse(hits_box((-1, 0.50001), (1, 0.50001)))
        self.short["steps"][1]["y"] = 0.85
        self.assertTrue(self.check(self.short)["collision"])
        self.assertFalse(self.check(self.short)["chain_ok"])

    def test_answer_decoupled(self):
        """Test final-answer accuracy independently from the validity of the generated steps."""
        bad = reference(Problem(1, 4.0), -1, 0.85)
        result = self.check(bad)
        self.assertEqual(
            (result["answer_ok"], result["chain_ok"], result["joint"]), (True, False, False)
        )
        self.short["answer"] += 0.02
        result = self.check(self.short)
        self.assertEqual(
            (result["answer_ok"], result["chain_ok"], result["joint"]), (False, True, False)
        )

    def test_old_checker_regressions(self):
        """Retain counterexamples for empty outputs, masked tokens and forged state values."""
        chain = train_route_model().generate(problem(True), Experiment.LATENT, 1)
        first, second = chain.steps
        d = first.decision
        invalid = replace(d, subtask=replace(d.subtask, valid=row(0)))
        for change in (
            dict(decision=invalid),
            dict(result=row()),
            dict(state_after=row(0, 1, 2)),
            dict(stop=0),
        ):
            edited = replace(chain, steps=(replace(first, **change), second))
            self.assertFalse(score_route(edited, True)[2])


class ActualModelTests(unittest.TestCase):
    """Check sampling, isolation, support and scoring against saved numerical model parameters."""

    @classmethod
    def setUpClass(cls):
        """Load the frozen questions and all three fitted settings for a common seed."""
        cls.cfg, cls.tasks, cls.version = frozen()
        cls.models = {tag: load_model(cls.cfg, cls.version, tag, 17)[0] for tag in "ABC"}
        cls.q = Problem(1.0, 4.83)

    def test_all_sources_are_local_or_standard(self):
        """Enforce the standard-library dependency boundary of the reference planner."""
        allowed = {
            "mini_pi",
            "src",
            "__future__",
            "json",
            "csv",
            "argparse",
            "math",
            "statistics",
            "sys",
            "dataclasses",
            "collections",
            "random",
            "time",
            "pathlib",
            "hashlib",
            "copy",
            "platform",
        }
        for path in list((ROOT / "src").rglob("*.py")) + [ROOT / "run_course.py"]:
            for node in ast.walk(ast.parse(path.read_text(encoding="utf8"))):
                if isinstance(node, ast.ImportFrom) and not node.level:
                    self.assertIn(node.module.split(".")[0], allowed)
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertIn(alias.name, allowed)

    def test_real_generation(self):
        """Require two directions, variable lengths and integer-only B outputs without access to
        the solver.
        """
        for tag, model in self.models.items():
            modes = set()
            lengths = set()
            for seed in range(50):
                with patch(
                    "src.prepare_demonstrations.reference", side_effect=AssertionError("调用了真解")
                ):
                    pred = model.predict(self.q, seed)
                modes.add(pred["steps"][0]["op"])
                lengths.add(len(pred["steps"]))
                if tag == "B":
                    self.assertIsNone(model.policy.flow)
                    self.assertIs(type(pred["answer"]), int)
                    for step in pred["steps"]:
                        for value in (step["y"], *step["result"]):
                            self.assertIs(type(value), int)
                else:
                    self.assertEqual(model.policy.expert.calls, 10 * len(pred["steps"]))
            self.assertEqual(modes, {"UP", "DOWN"})
            if tag != "A":
                self.assertEqual(lengths, {2, 3})

    def test_only_budget_head_differs(self):
        """Verify that A and C differ only in parameters and inputs related to the budget
        comparison.
        """
        a, c = self.models["A"], self.models["C"]
        for seed in self.cfg["train_seeds"]:
            aw, cw = (read(ROOT / f"weights/{tag}_{seed}.json")["model"] for tag in ("A", "C"))
            self.assertEqual({k for k in aw if aw[k] != cw[k]}, {"setting", "budget"})
        for seed in range(20):
            self.assertEqual(
                a.predict(self.q, seed)["steps"][0], c.predict(self.q, seed)["steps"][0]
            )

    def test_high_gate_and_no_action_leak(self):
        """Check that neither prior actions nor hidden coordinates bypass the height switch."""
        for tag in "AC":
            model = self.models[tag]
            outputs = []
            for h in (0.8, 1.2):
                ctx = LatentContext(row(1.0, 4.83, 0.94257, h, 0), (word(UP),), model.access)
                cache = model.policy.cache_prefix(
                    self.q.question().observation, self.q.question().goal, ctx.high_memory()
                )
                self.assertNotIn(0.94257, cache.layers[0].value.data)
                if tag == "A":
                    self.assertNotIn(h, cache.layers[0].value.data)
                outputs.append(
                    model.policy.predict_subtask(self.q.question(), context=ctx).ids.data[0]
                )
            self.assertEqual(outputs[0] == outputs[1], tag == "A")
            if tag == "C":
                self.assertEqual(outputs, [WITHIN, OVER])
        step = model.generate(self.q.question(), Experiment.FEEDBACK, 42).steps[0]
        v = visible_step(step.decision, step.result, Experiment.BASELINE)
        self.assertIsNone(v.result)
        self.assertFalse(hasattr(v, "decision"))

    def test_discrete_controls_continuous(self):
        """Exercise the dependence of action generation on the predicted discrete skill."""
        m = self.models["C"]
        q = self.q.question()
        y = [
            m.policy.sample_actions(q.observation, word(op), 9, context=m.start_context(q)).data[0]
            for op in (UP, DOWN)
        ]
        self.assertTrue(y[0] > 0 > y[1])
        for prev in (0.8, 1.2):
            ctx = LatentContext(row(1.0, 4.83, prev, 0.9, 0), (word(UP),), m.access)
            v = m.policy.sample_actions(q.observation, word(OVER), 1, context=ctx).data[0]
            self.assertAlmostEqual(1.25 * v, prev, places=7)

    def test_euler_endpoint_and_stop_budget(self):
        """Check the numerical flow endpoint and the distinction between stopping and budget
        exhaustion.
        """
        m = self.models["C"]
        for seed in range(32):
            first = m.predict(self.q, seed)["steps"][0]
            mu, sigma = m.policy.weights["first"][first["op"]]
            self.assertAlmostEqual(first["y"], 1.25 * (mu + sigma * noise(seed)), places=12)
        limit = FittedPlanner(m.policy.weights, {**self.cfg, "limit": 1})
        self.assertIsNone(limit.predict(self.q, 428)["answer"])
        weights = deepcopy(m.policy.weights)
        weights["stop"] = [1] * 5
        wrong = FittedPlanner(weights, self.cfg).predict(self.q, 428)
        self.assertEqual(len(wrong["steps"]), 1)
        self.assertFalse(check_route(1.0, 4.83, wrong)["joint"])

    def test_mask_cache_and_isolation(self):
        """Verify cache isolation and mask permissions across the policy branches."""
        p, f, x, h = Stream.PREFIX, Stream.FAST, Stream.ACTION, Stream.TEXT
        streams = (p, p, f, f, x, x, h)
        valid = row(1, 0, 1, 1, 1, 1, 1)
        self.assertEqual(
            FAST_READ.materialize(row(1, 0), valid, key_streams=streams).data,
            (1, 0, 1, 0, 0, 0, 0) + (0,) * 7,
        )
        self.assertEqual(
            ACTION_READ.materialize(row(1, 1), valid, key_streams=streams).data,
            (1, 0, 0, 0, 1, 1, 0) * 2,
        )
        self.assertEqual(PREFIX_READ.materialize(row(1, 1), row(1, 1)).data, (1,) * 4)
        self.assertEqual(
            SUBTASK_READ.materialize(row(1), row(1, 1, 1), key_streams=(p, h, h)).data, (1, 1, 1)
        )
        with self.assertRaises(ValueError):
            FAST_READ.materialize(row(1), row(1, 1))

    def test_native_and_total_denominator(self):
        """Check agreement of native-chain scoring and the full scheduled denominator."""
        for tag, m in self.models.items():
            q = self.q.question()
            chain = m.generate(q, Experiment(tag), 428)
            record = check_course_chain(q, chain, 0.01, 0, discrete=tag == "B")
            self.assertTrue(record.joint_success)
            summary = summarize([record, check_course_chain(q, None, 0.01, 0, discrete=False)])
            self.assertEqual((summary["joint"], summary["error_n"]), (0.5, 1))

    def test_families_and_seeds(self):
        """Enforce independent family splits and a reproducible seed schedule."""
        families = {}
        for task in self.tasks + lines(ROOT / "data/repair_manifest.jsonl"):
            self.assertEqual(families.setdefault(task["p"], task["split"]), task["split"])
        self.assertEqual(len(families), 160)
        ids = {t["id"] for t in self.tasks if t["split"] == "train"}
        used = set()
        for seed in self.cfg["train_seeds"]:
            demos = ROOT / f"data/train_{seed}.jsonl"
            self.assertEqual({s["id"] for s in lines(demos)}, ids)
            for tag in "ABC":
                self.assertEqual(digest(demos), read(ROOT / f"weights/{tag}_{seed}.json")["data"])
            for t, d, s in schedule(self.tasks, self.cfg, "test", seed):
                for k in range(self.cfg["limit"]):
                    self.assertNotIn(s + 2 * k, used)
                    used.add(s + 2 * k)

    def test_schedule_missing_duplicate_or_swapped(self):
        """Count missing attempts and reject duplicate or incorrectly matched predictions."""
        raw = lines(ROOT / "outputs/test_C_17.jsonl")
        args = (
            self.tasks,
            self.cfg,
            "test",
            "C",
            17,
            self.version,
            digest(ROOT / "weights/C_17.json"),
        )
        subset = list(evaluate_rows(*args, raw[1:]))
        self.assertEqual(len(subset), 1536)
        self.assertEqual(subset[0]["first_error"], "missing")
        with self.assertRaises(ValueError):
            index_records(raw + raw[:1])
        raw[0]["seed"] += 1
        with self.assertRaises(ValueError):
            list(evaluate_rows(*args, raw))

    def test_support_bounds(self):
        """Verify the bounded reference support and isolation of additional audit questions."""
        for seed in self.cfg["train_seeds"]:
            w = read(ROOT / f"weights/C_{seed}.json")["model"]
            fixed = constrain_first_law(w, 1e-7)
            for op, (mu, sigma) in fixed["first"].items():
                for u in (-1, 1):
                    self.assertTrue(0.75 < abs(1.25 * (mu + sigma * u)) < 1.25)
            self.assertEqual({k for k in w if w[k] != fixed[k]}, {"first"})
