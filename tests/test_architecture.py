"""Test policy scheduling, access rules, documentation coverage and allowed numerical
dependencies.
"""

import ast
import io
import tokenize
import unittest
from pathlib import Path
from unittest.mock import create_autospec

from inspect_policy_shapes import ShapeOnly, example_window, inspection_policy, token_slots
from mini_pi.course_chain import CourseChainModel, Experiment
from mini_pi.independent_evaluation import Verdict
from mini_pi.layers.attention_mask import (
    ACTION_READ,
    FAST_READ,
    PREFIX_READ,
    SUBTASK_READ,
    Stream,
)
from mini_pi.mini_pi_config import MiniPiConfig
from mini_pi.mini_pi_policy import MiniPi
from mini_pi.online_rollout import replan
from mini_pi.training_loop import AdamW, train_stage
from mini_pi.training_objectives import Stage

ROOT = Path(__file__).resolve().parents[1]


class TestArchitecture(unittest.TestCase):
    """Verify the original policy interface with call-recording stand-ins for expensive numerical
    operations.
    """

    def setUp(self):
        """Build a fresh configuration, shape-only window and instrumented policy for each test."""
        self.c = MiniPiConfig()
        self.w = example_window(self.c)
        self.model = inspection_policy(self.c)

    def test_real_policy_never_fakes_predictions(self):
        """Reject prediction requests when the backbone has no initialized weights."""
        with self.assertRaisesRegex(RuntimeError, "初始化"):
            MiniPi(self.c).decide(self.w.question, seed=1)

    def test_configuration_and_shapes(self):
        """Check custom dimensions and reject incompatible image and frequency settings."""
        for kwargs in (dict(image_size=31), dict(flow_steps=0), dict(head_dim=7)):
            with self.assertRaises(ValueError):
                MiniPiConfig(**kwargs)
        c = MiniPiConfig(horizon=5, action_dim=3, flow_steps=2, cameras=1)
        model = inspection_policy(c, batch=2)
        out = model.decide(example_window(c, 2).question, seed=2)
        self.assertEqual(out.actions.shape, (2, 5, 3))
        self.assertEqual(model.expert.velocity.call_count, 2)
        self.assertEqual(self.c.prefix_length(self.c.goal_tokens), 64)
        self.assertEqual(self.c.prefix_length(self.c.subtask_tokens), 48)

    def test_no_teacher_or_fast_at_inference(self):
        """Verify that inference uses neither teacher labels nor the training action codec."""
        out = self.model.decide(self.w.question, seed=3)
        high, low = self.model.vlm.embed_prefix.call_args_list
        self.assertIs(high.args[1], self.w.question.goal)
        self.assertIs(low.args[1], out.subtask)
        self.assertIs(out.subtask, self.model.vlm.generate_subtask.return_value)
        self.model.vlm.teacher_logits.assert_not_called()
        self.model.fast.encode.assert_not_called()
        self.model.flow.training_pair.assert_not_called()

    def test_one_low_cache_per_action_block(self):
        """Require all Euler steps for one chunk to use the same low-level cache."""
        self.model.decide(self.w.question, seed=0)
        self.assertEqual(self.model.vlm.prefill.call_count, 2)
        calls = self.model.expert.velocity.call_args_list
        self.assertEqual(len(calls), self.c.flow_steps)
        self.assertEqual(len(calls[0].args[0].layers), self.c.layers)
        for call in calls:
            self.assertIs(call.args[0], calls[0].args[0])
            self.assertIs(call.args[2], ACTION_READ)
        for i, call in enumerate(self.model.flow.batch_time.call_args_list):
            self.assertAlmostEqual(call.args[1], 1 - i / self.c.flow_steps)
        steps = self.model.flow.euler_step.call_args_list
        self.assertEqual(len(steps), self.c.flow_steps)
        self.assertAlmostEqual(sum(call.kwargs["dt"] for call in steps), -1)

    def test_mask_direction(self):
        """Verify the permitted query-to-key directions and causal offsets for each stream."""
        p, h, f, x = Stream.PREFIX, Stream.TEXT, Stream.FAST, Stream.ACTION
        plans = (PREFIX_READ, SUBTASK_READ, FAST_READ, ACTION_READ)
        self.assertEqual(
            [(m.query, m.keys, m.causal_self) for m in plans],
            [(p, (p,), False), (h, (p, h), True), (f, (p, f), True), (x, (p, x), False)],
        )

    def test_training_stages(self):
        """Distinguish discrete pretraining from post-training with the additional flow objective."""
        for stage in Stage:
            m = inspection_policy(self.c)
            loss = m.compute_loss(self.w, stage, 4)
            text, fast = m.vlm.teacher_logits.call_args_list
            self.assertIs(text.args[1], self.w.subtask)
            self.assertIs(text.args[2], SUBTASK_READ)
            self.assertIs(fast.args[2], FAST_READ)
            self.assertIs(m.vlm.embed_prefix.call_args_list[1].args[1], self.w.subtask)
            self.assertEqual(loss.flow is None, stage is Stage.PRETRAIN)
            self.assertEqual(m.expert.velocity.call_count, int(stage is Stage.POSTTRAIN))
            if stage is Stage.POSTTRAIN:
                self.assertIs(m.expert.velocity.call_args.args[0], fast.args[0])
                self.assertIs(m.objectives.flow_error.call_args.args[2], self.w.time_valid)

    def test_training_order(self):
        """Require gradient reset, forward computation, backpropagation and an optimizer update in
        order.
        """
        optimizer = create_autospec(AdamW, instance=True)
        list(train_stage(self.model, [self.w, self.w], optimizer, Stage.PRETRAIN, 0))
        self.assertEqual(
            [entry[0] for entry in optimizer.method_calls], ["zero_grad", "backward", "step"] * 2
        )

    def test_refresh_only_actions(self):
        """Check that a new observation may refresh actions while retaining a prior skill."""
        old = self.model.decide(self.w.question, seed=1)
        new = example_window(self.c).question
        now = replan(self.model, new, old, False, seed=2)
        self.assertIs(now.subtask, old.subtask)
        self.assertEqual(self.model.vlm.generate_subtask.call_count, 1)
        self.assertIs(self.model.vlm.embed_prefix.call_args.args[0], new.observation)

    def test_course_feedback_and_stop(self):
        """Validate result visibility and the rule that an answer follows a predicted stop."""
        for mode in (Experiment.BASELINE, Experiment.FEEDBACK):
            chain = CourseChainModel(self.model)
            chain.next_subtask = create_autospec(chain.next_subtask, return_value=token_slots(1, 8))
            chain.predict_result = create_autospec(
                chain.predict_result, return_value=ShapeOnly((1, 4))
            )
            chain.predict_stop = create_autospec(chain.predict_stop, side_effect=[False, True])
            chain.predict_answer = create_autospec(
                chain.predict_answer, return_value=ShapeOnly((1, 1))
            )
            result = chain.generate(self.w.question, mode, seed=7)
            self.assertEqual(len(result.steps), 2)
            self.assertIsNotNone(result.answer)
            history = chain.next_subtask.call_args.args[1]
            self.assertEqual(history[0].result is not None, mode is Experiment.FEEDBACK)
            self.assertEqual(chain.predict_stop.call_args.args[1][0], history[0])
            chain.predict_answer.assert_called_once()

    def test_budget_exhaustion_is_not_stop(self):
        """Retain an unanswered attempt if the model exhausts all available steps."""
        model = inspection_policy(MiniPiConfig(chain_limit=1))
        chain = CourseChainModel(model)
        chain.predict_result = create_autospec(chain.predict_result, return_value=ShapeOnly((1, 4)))
        chain.predict_stop = create_autospec(chain.predict_stop, return_value=False)
        result = chain.generate(self.w.question, Experiment.FEEDBACK, seed=9)
        self.assertIsNone(result.answer)
        self.assertFalse(result.steps[-1].stop)
        self.assertFalse(Verdict(True, True, False, "漏步骤", 0.1, 0.2, 10).joint_success)

    def test_discrete_baseline_separate(self):
        """Reject a missing categorical checkpoint before the continuous branch can run."""
        with self.assertRaisesRegex(RuntimeError, "全离散"):
            CourseChainModel(self.model).generate(self.w.question, Experiment.DISCRETE, 0)
        self.model.flow.initial_noise.assert_not_called()

    def test_english_docstrings_and_comments(self):
        """Require English documentation for every Python module, class and function and check
        comments.
        """
        files = list((ROOT / "mini_pi").rglob("*.py"))
        files += list((ROOT / "src").rglob("*.py"))
        files += list((ROOT / "tests").glob("*.py")) + list(ROOT.glob("*.py"))
        for launcher in (*ROOT.glob("*.sh"), *ROOT.glob("*.command")):
            for line in launcher.read_text(encoding="utf8").splitlines():
                if line.lstrip().startswith("#"):
                    self.assertTrue(line.isascii(), launcher.name)
        for path in files:
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source)
            # Tokenization leaves translated UI messages and training labels untouched.
            for token in tokenize.generate_tokens(io.StringIO(source).readline):
                if token.type == tokenize.COMMENT:
                    self.assertTrue(token.string.isascii(), f"{path.name}:{token.start[0]}")
            for node in ast.walk(tree):
                if isinstance(
                    node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef, ast.Module)
                ):
                    name = getattr(node, "name", "module")
                    description = ast.get_docstring(node) or ""
                    self.assertRegex(description, r"[A-Za-z]{3,}", f"{path.name} {name}")
                    self.assertTrue(description.isascii(), f"{path.name} {name}")

    def test_no_external_model_packages(self):
        """Limit core imports to local code, standard modules, NumPy arrays and the simulation
        adapter.
        """
        for path in (ROOT / "mini_pi").rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertIn(
                            (path.name, alias.name),
                            {("autodiff.py", "numpy"), ("reacher_simulator.py", "gymnasium")},
                        )
                if isinstance(node, ast.ImportFrom) and not node.level:
                    self.assertIn(
                        node.module,
                        {
                            "__future__",
                            "dataclasses",
                            "typing",
                            "enum",
                            "collections",
                            "contextlib",
                            "contextvars",
                            "json",
                            "pathlib",
                        },
                    )
