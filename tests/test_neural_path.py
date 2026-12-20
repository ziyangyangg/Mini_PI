"""Check real numerical computation, sampling, masking and checkpoint behavior on small inputs."""

from __future__ import annotations

import unittest
from dataclasses import replace

from mini_pi.autodiff import np


@unittest.skipIf(np is None, "神经网络测试需要 NumPy，请使用项目启动器")
class NeuralTests(unittest.TestCase):
    """Exercise the neural path from self-collected observations through independent scoring."""

    def test_stages(self):
        """Run each of the eight probes as a separately identifiable subtest."""
        from monitor_network import STAGES

        for name, probe in STAGES:
            with self.subTest(stage=name):
                self.assertTrue(probe())

    def test_central_difference_transformer(self):
        """Compare analytical and central directional derivatives through a full modulated
        Transformer block.
        """
        from mini_pi.autodiff import Value
        from mini_pi.layers.attention_mask import ACTION_READ, segment_mask
        from mini_pi.layers.transformer_block import transformer_block
        from mini_pi.parameters import Parameters

        rng = np.random.default_rng(77)
        p = Parameters(91)
        block = p.block("expert.test", 8, 2, 4, "action")
        for weight in p.items.values():
            weight.data = weight.data.astype(float)
        x = Value(rng.normal(size=(2, 3, 8)), True)
        t = Value(rng.normal(size=(2, 8)), True)
        pos = np.array([[0, 1, 2], [0, 1, 2]])
        mask = segment_mask(ACTION_READ, np.ones((2, 3), bool))

        def function():
            """Return a mean-square scalar involving every attention head for finite differences."""
            y, _ = transformer_block(x, pos, mask, block, time_condition=t)
            return (y * y).mean()

        function().backward()
        for data in (
            x,
            t,
            block.attention.query,
            block.attention.key,
            block.attention.value,
            block.gate,
        ):
            u = rng.normal(size=data.shape)
            original = data.data.copy()
            data.data = original + 1e-5 * u
            plus = function().data
            data.data = original - 1e-5 * u
            minus = function().data
            data.data = original
            self.assertAlmostEqual(
                float((plus - minus) / 2e-5), float((data.grad * u).sum()), places=6
            )

    def test_loss_mask(self):
        """Require zero gradient outside the intersection of active time and control masks."""
        from mini_pi.autodiff import Value
        from mini_pi.training_objectives import Objectives

        x = Value(np.ones((1, 2, 2)), True)
        loss = Objectives().flow_error(
            x, np.zeros(x.shape), np.array([[True, False]]), np.array([[False, True]])
        )
        loss.backward()
        self.assertEqual(float(loss.data), 1.0)
        self.assertEqual(x.grad.tolist(), [[[0.0, 2.0], [0.0, 0.0]]])

    def test_codec(self):
        """Check default capacity, action merge decoding and rejection of a missing end token."""
        from mini_pi.fast_action_codec import FastActionCodec
        from mini_pi.mini_pi_config import MiniPiConfig
        from mini_pi.training_loop import load_checkpoint
        from monitor_network import sample

        c = MiniPiConfig()
        codec = FastActionCodec(c)
        base = np.zeros((1, c.horizon, c.action_dim), "f")
        initial = codec.encode(
            base, np.ones((1, c.horizon), bool), np.ones((1, c.action_dim), bool)
        )
        self.assertTrue(np.array_equal(codec.decode(initial), base))
        from src.experiment_io import ROOT

        m, _, _, _ = load_checkpoint(ROOT / "weights/reacher_posttrain.npz")
        self.assertGreater(len(m.fast.merges), 0)
        w = sample()
        tokens = m.fast.encode(w.actions, w.time_valid, w.question.observation.control_valid)
        with self.assertRaises(ValueError):
            m.fast.decode(replace(tokens, valid=np.zeros_like(tokens.valid)))

    def test_bounded_new_inputs_and_single_chain(self):
        """Compare single-question and batched decoding and reject a mismatched set of learned
        heads.
        """
        from evaluate_neural_course import load_group
        from mini_pi.course_chain import CourseChainModel, Experiment
        from mini_pi.neural_route import sample_route, to_chain
        from src.route_task import Problem

        for tag in "ABC":
            m, heads = load_group(tag, 17)
            backend = CourseChainModel(m, route_heads=heads)
            query = Problem(1.0, 4.83).question()
            pred = backend.generate(query, Experiment(tag), 12)
            raw, _ = sample_route(m, heads, np.array([1.0]), np.array([4.83]), [12])
            self.assertEqual(pred, to_chain(raw[0], tag == "B"))
            with self.assertRaises(ValueError):
                backend.generate(query, Experiment("C" if tag != "C" else "B"), 12)

    def test_seeded_sampling(self):
        """Verify deterministic replay at a fixed seed and the ability to sample both route signs."""
        from evaluate_neural_course import load_group
        from mini_pi.neural_route import sample_route

        m, h = load_group("C", 43)
        x = np.ones(64)
        a, _ = sample_route(m, h, x, 4.8 * x, range(64))
        b, _ = sample_route(m, h, x, 4.8 * x, range(64))
        self.assertEqual(a, b)
        self.assertEqual({s["steps"][0]["op"] for s in a}, {"UP", "DOWN"})

    def test_stability(self):
        """Exercise extreme logits, fully masked rows and invalid dropout probabilities."""
        from mini_pi.layers.activation_functions import masked_softmax, sigmoid
        from mini_pi.layers.normalization_and_regularization import dropout

        x = np.array([[1e4, -1e4]])
        y = sigmoid(x)
        self.assertEqual(y.data.tolist(), [[1.0, 0.0]])
        self.assertEqual(masked_softmax(x, True).data.tolist(), [[1.0, 0.0]])
        with self.assertRaises(ValueError):
            dropout(y, 1, True, 9)
