"""Test the optional recurrent route experiment with controlled state interventions."""

import unittest
from dataclasses import replace
from unittest.mock import create_autospec, patch

from inspect_policy_shapes import example_window, inspection_policy
from mini_pi.course_chain import CourseChainModel, Experiment
from mini_pi.latent_dynamics import LatentAccess, LatentContext
from mini_pi.route_dynamics import OVER, UP, WITHIN, row, word
from mini_pi.training_loop import AdamW, train_stage
from mini_pi.training_objectives import Stage
from route_feedback_demo import (
    intervene,
    paired_counts,
    problem,
    score_route,
    train_route_model,
)


class TestLatentFeedback(unittest.TestCase):
    """Check that continuous state can separately affect planning and action generation."""

    @classmethod
    def setUpClass(cls):
        """Fit the numerical transition and readout parameters once for paired tests."""
        cls.model = train_route_model()

    def test_state_continuity_and_reset(self):
        """Preserve state across consecutive steps and reset it between questions."""
        q = problem(True)
        first = self.model.generate(q, Experiment.LATENT, 1)
        second = self.model.generate(q, Experiment.LATENT, 2)
        self.assertEqual(self.model.generate(q, Experiment.LATENT, 1), first)
        self.assertNotEqual(first.steps[0].result, second.steps[0].result)
        for chain in (first, second):
            self.assertEqual(len(chain.steps), 2)
            self.assertEqual(chain.steps[0].state_before, row(0, 0, 0))
            self.assertIs(chain.steps[0].state_after, chain.steps[1].state_before)
            self.assertEqual(score_route(chain, True), (True, True, True))

    def test_one_transition_per_chunk(self):
        """Require exactly one latent transition for each completed action chunk."""
        core = self.model.dynamics
        expert = self.model.policy.expert
        with (
            patch.object(type(core), "transition", wraps=core.transition) as update,
            patch.object(expert, "velocity", wraps=expert.velocity) as velocity,
        ):
            chain = self.model.generate(problem(False), Experiment.LATENT, 20)
        self.assertEqual(update.call_count, len(chain.steps))
        self.assertEqual(
            velocity.call_count, len(chain.steps) * self.model.policy.config.flow_steps
        )

    def test_state_changes_high_level(self):
        """Change the high-level budget decision by modifying only the accessible state."""
        for action in (True, False):
            for high in (True, False):
                access = LatentAccess(high, action)
                low_h = intervene(self.model, 0.8, access)[0]
                high_h = intervene(self.model, 1.2, access)[0]
                if high:
                    self.assertEqual((low_h, high_h), (WITHIN, OVER))
                else:
                    self.assertEqual(low_h, high_h)

    def test_direct_action_influence(self):
        """Measure the direct action effect of state with the current skill fixed."""
        for high in (True, False):
            for action in (True, False):
                access = LatentAccess(high, action)
                d1, y1 = intervene(self.model, 0.8, access)
                d2, y2 = intervene(self.model, 0.95, access)
                self.assertEqual(d1, d2)
                self.assertAlmostEqual(y2 - y1, 0.15 if action else 0, places=6)

    def test_causal_training_prefix(self):
        """Construct teacher contexts using only decisions before the supervised step."""
        q = problem(False)
        target = self.model.generate(q, Experiment.LATENT, 2)
        first, second = target.steps
        altered = replace(
            target,
            answer=row(999),
            steps=(
                replace(first, result=row(8, 9), state_after=row(9, 9, 9)),
                replace(second, decision=first.decision, stop=False),
            ),
        )
        before = tuple(self.model.teacher_contexts(q, target))
        after = tuple(self.model.teacher_contexts(q, altered))
        self.assertEqual(before, after)
        self.assertEqual(before[1].state, first.state_after)
        self.assertEqual(before[1].past_subtasks, (first.decision.subtask,))

    def test_training_inference_use_same_memory(self):
        """Align the history exposed to each branch during training and inference."""
        q = problem(True)
        chain = self.model.generate(q, Experiment.LATENT, 2)
        batches = tuple(self.model.teacher_windows(q, chain, (row(1), row(1))))
        policy = inspection_policy(self.model.policy.config)
        optimizer = create_autospec(AdamW, instance=True)
        list(train_stage(policy, batches, optimizer, Stage.POSTTRAIN, 6))
        history = policy.vlm.embed_prefix.call_args_list[2:4]
        policy.decide(q, seed=4, context=batches[1].context)
        actual = policy.vlm.embed_prefix.call_args_list[4:6]
        for training, inference in zip(history, actual):
            self.assertEqual(training.kwargs["memory"], inference.kwargs["memory"])
        self.assertEqual(len(actual[0].kwargs["memory"].past_subtasks), 1)
        self.assertEqual(actual[1].kwargs["memory"].past_subtasks, ())
        self.assertIs(actual[0].kwargs["memory"].state, actual[1].kwargs["memory"].state)

    def test_hidden_states_do_not_enter_prefix(self):
        """Exclude a hidden state from the actual prefix when read access is disabled."""
        policy = inspection_policy(self.model.policy.config)
        sample = example_window(policy.config)
        context = LatentContext(row(1, 2, 3), (word(UP),), LatentAccess(False, False))
        policy.decide(sample.question, 0, context=context)
        high, low = policy.vlm.embed_prefix.call_args_list
        self.assertIsNone(high.kwargs["memory"].state)
        self.assertNotIn("memory", low.kwargs)
        with self.assertRaises(ValueError):
            CourseChainModel(policy).generate(sample.question, Experiment.LATENT, 0)
        with self.assertRaises(ValueError):
            policy.decide(sample.question, 0, context=LatentContext(row(1.0)))

    def test_no_answer_when_budget_exhausted(self):
        """Keep an unfinished chain unanswered at the generation limit."""
        local = train_route_model()
        local.policy.config = replace(local.policy.config, chain_limit=1)
        result = local.generate(problem(True), Experiment.LATENT, 2)
        self.assertEqual(len(result.steps), 1)
        self.assertIsNone(result.answer)
        self.assertFalse(result.steps[0].stop)

    def test_readout_is_not_state(self):
        """Verify that the public result omits the internal progress coordinate."""
        core = self.model.dynamics
        q = problem(True)
        clean = self.model.generate(q, Experiment.LATENT, 1)
        with patch.object(type(core), "read_result", return_value=row(100, 100)):
            edited = self.model.generate(q, Experiment.LATENT, 1)
        self.assertEqual(edited.steps[-1].decision, clean.steps[-1].decision)
        self.assertEqual(edited.answer, clean.answer)
        self.assertFalse(score_route(edited, True)[2])

    def test_factorial_readout(self):
        """Evaluate the paired effect of the two independent state access switches."""
        results = paired_counts(self.model, 64)
        self.assertGreater(results[True, True][2], 55)
        self.assertGreater(results[True, True][0], results[False, True][0])
        self.assertEqual(results[True, False][0], results[True, True][0])
        self.assertLess(results[True, False][1], results[True, True][1])
