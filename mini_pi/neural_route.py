"""Generate the first waypoint with a neural policy, then decode the budget branch, stop and route
length.
"""

from __future__ import annotations

from .autodiff import inference, np
from .course_chain import Chain, ChainStep
from .layers.activation_functions import gelu, masked_softmax
from .layers.attention_mask import FAST_READ, SUBTASK_READ
from .layers.linear_and_embedding import linear
from .parameters import Parameters
from .route_dynamics import DOWN, OVER, UP, WITHIN, ordinate, row, word
from .tensor_contracts import Decision, Observation, Question, Tokens, TrainingWindow
from .training_objectives import Objectives

EXIT = 7
OPS = ("UP", "DOWN", "WITHIN", "OVER", "EXIT")


def diagram(p):
    """Rasterize an 8 by 8 schematic from the public spacing p without drawing a route or target
    height.
    """
    batch_size = len(p)
    frame = np.zeros((batch_size, 1, 8, 8, 3), np.uint8)
    frame[:, :, 3:5, 3:5, 0] = 220
    spacing_code = ((p - 0.8) * 255 / 0.4).clip(0, 255).astype("uint8")
    frame[:, 0, 4, 0, 1], frame[:, 0, 4, 1, 1] = spacing_code, 255 - spacing_code
    frame[:, 0, 4, 7, 2], frame[:, 0, 4, 6, 2] = spacing_code, 255 - spacing_code
    return frame


def question(p, b):
    """Encode the public horizontal gap p, length budget b and constant route instruction."""
    p, b = np.asarray(p, "f"), np.asarray(b, "f")
    # Center the horizontal gap at 1 and the budget near the symmetric route length 2 + 2 sqrt(2).
    normalized_state = np.stack(((p - 1) * 5, (b - 4.83) * 2), axis=1)
    mask = np.ones((len(p), 1), bool)
    obs = Observation(
        diagram(p), mask, normalized_state, np.ones_like(normalized_state, bool), mask
    )
    return Question(obs, Tokens(np.full(mask.shape, 9, int), mask))


def first_window(p, b, sign, h):
    """Transform demonstrated height h into unbounded z for the first scalar flow training window."""
    inputs = question(p, b)
    mask = inputs.goal.valid
    direction_tokens = Tokens(np.where(sign[:, None] > 0, UP, DOWN), mask)
    # Invert h = 1 + 0.25 tanh(z). Clipping keeps both endpoints finite in float32.
    latent_height = np.arctanh(np.clip(4 * (h - 1), -0.999999, 0.999999)).astype("f")
    return TrainingWindow(inputs, direction_tokens, latent_height[:, None, None], mask)


def scalar_loss(logits, y):
    """Treat a scalar logit as the positive-class score against a zero negative-class score."""
    batch_size = logits.shape[0]
    from .autodiff import concatenate

    out = concatenate((logits * 0, logits), 1)
    return Objectives().cross_entropy(
        out, Tokens(y.astype(int).reshape(batch_size), np.ones(batch_size, bool))
    )


class RouteHeads:
    """Fit separate small neural heads for the budget decision, terminal length and legal
    stopping.
    """

    def __init__(self, setting, seed):
        """Initialize independent two-layer regressors with the same random stream across paired
        settings.
        """
        if setting not in ("A", "B", "C"):
            raise ValueError("未知神经链设置")
        self.setting = setting
        self.params = Parameters(seed + 1700)
        for name, n, d in [("budget", 4, 16), ("length", 2, 32), ("stop", 5, 8)]:
            self.params.param(name + ".in", n, d)
            self.params.param(name + ".bias", d, fill=0)
            self.params.param(name + ".out", d, 1)
            self.params.param(name + ".base", 1, fill=0)

    def mlp(self, name, x):
        """Apply the named input projection, hand-written GELU and scalar output projection."""
        p = self.params.items
        h = gelu(linear(x, p[name + ".in"], p[name + ".bias"]))
        return linear(h, p[name + ".out"], p[name + ".base"])

    def budget(self, p, b, sign, h):
        """Score WITHIN from spacing, budget, direction and the height channel enabled only in B
        and C.
        """
        # A uses a constant zero fourth feature. The signed coordinate must never bypass this
        # gate.
        hslot = (h - 1) * 4 if self.setting != "A" else np.zeros_like(p)
        x = np.stack(((p - 1) * 5, (b - 4.83) * 3, sign, hslot), axis=-1).astype("f")
        return self.mlp("budget", x)

    def terminal(self, p, h):
        """Predict the centered and scaled path length from public spacing and the last generated
        height.
        """
        return self.mlp("length", np.stack(((p - 1) * 4, (h - 1) * 3), axis=-1).astype("f"))

    def termination(self, ops):
        """Predict a stop logit from the current skill one-hot vector without a target length or
        step index.
        """
        return self.mlp("stop", np.eye(5, dtype="f")[np.asarray(ops) - UP])

    def losses(self, p, b, sign, h, within, length):
        """Compute branch and stop cross-entropies and normalized length regression on
        demonstrations.
        """
        if self.setting == "B":
            h = np.rint(h * 200) / 200
            length = np.rint(length * 200) / 200
        branch = scalar_loss(self.budget(p, b, sign, h), within)
        # Center and scale target lengths for training. Undo this affine transform only at
        # decoding.
        residual = self.terminal(p, h)[:, 0] - (length - 4.83) * 3
        answer = (residual * residual).mean()
        ops = np.concatenate(
            (
                np.where(sign > 0, UP, DOWN),
                np.where(within, WITHIN, OVER),
                np.full(int((~within).sum()), EXIT),
            )
        )
        stop = scalar_loss(self.termination(ops), (ops == WITHIN) | (ops == EXIT))
        return branch, answer, stop


def draw(probs, uniforms):
    """Invert each row's categorical cumulative distribution using its supplied uniform sample."""
    return np.minimum(
        (np.cumsum(probs, axis=-1) < uniforms[:, None]).sum(axis=1), probs.shape[1] - 1
    )


def first_logits(model, cache, mask):
    """Read only the beginning-of-sequence symbol to predict the first skill or action code."""
    valid = np.ones((len(cache.valid), 1), bool)
    return model.vlm.decode_inputs(cache, np.ones(valid.shape, int), valid, mask)[:, 0, :]


def sample_route(model, heads, p, b, seeds):
    """Sample complete chains with independent direction and height streams. Unfinished rows
    retain no answer.
    """
    with inference():
        inputs = question(p, b)
        goal_cache = model.cache_prefix(inputs.observation, inputs.goal)
        logits = first_logits(model, goal_cache, SUBTASK_READ)
        direction = masked_softmax(logits[:, UP : DOWN + 1], True).data
        # Independent seed tags 71 and 83 let A and C replay identical direction and height draws.
        uniforms = np.asarray([np.random.default_rng([int(seed), 71]).random() for seed in seeds])
        codes = UP + draw(direction, uniforms)
        sign = np.where(codes == UP, 1, -1)
        skill = Tokens(codes[:, None], inputs.goal.valid)
        skill_cache = model.cache_prefix(inputs.observation, skill)
        discrete = heads.setting == "B"
        calls = 0
        if discrete:
            # Ignore the three special IDs. The next 101 bins encode grid indices 150 through 250.
            scores = first_logits(model, skill_cache, FAST_READ)[:, 3:104]
            prob = masked_softmax(scores, True).data
            quantiles = np.array(
                [np.random.default_rng([int(seed), 83]).random() for seed in seeds]
            )
            tokens = 150 + draw(prob, quantiles)
            height = tokens / 200.0
        else:
            # Each route gets one independent scalar noise sample and ten Euler updates by
            # default.
            noisy_height = np.asarray(
                [np.random.default_rng([int(seed), 83]).normal() for seed in seeds], "f"
            )[:, None, None]
            for k in range(model.config.flow_steps):
                flow_time = model.flow.batch_time(len(p), 1 - k / model.config.flow_steps)
                velocity = model.predict_velocity(
                    skill_cache, noisy_height, flow_time, inputs.observation.control_valid
                )
                noisy_height = model.flow.euler_step(
                    noisy_height, velocity, -1 / model.config.flow_steps
                )
                calls += 1
            height = 1 + 0.25 * np.tanh(noisy_height[:, 0, 0].astype(float))
        records = []
        for i, op in enumerate(codes):
            y = int(sign[i] * tokens[i]) if discrete else float(sign[i] * height[i])
            records.append(dict(steps=[], answer=None))
            records[-1]["steps"].append(
                dict(op=OPS[int(op) - UP], y=y, result=[y, abs(y)], stop=False)
            )
        # Keep original row indices when completed routes leave the batch.
        active_rows = np.arange(len(p))
        # Recover the previous generated result only for rows still active at this step.
        for k in range(model.config.chain_limit):
            if not len(active_rows):
                break
            if k == 0:
                current_skills = codes[active_rows]
            elif k == 1:
                prev = [records[i]["steps"][-1] for i in active_rows]
                previous_height = np.array([s["result"][1] for s in prev]) / (
                    200 if discrete else 1
                )
                previous_sign = np.array([1 if s["op"] == "UP" else -1 for s in prev])
                score = heads.budget(
                    p[active_rows], b[active_rows], previous_sign, previous_height
                ).data[:, 0]
                current_skills = np.where(score >= 0, WITHIN, OVER)
            else:
                current_skills = np.full(len(active_rows), EXIT)
            stops = heads.termination(current_skills).data[:, 0] >= 0
            for j, i in enumerate(active_rows):
                trace = records[i]["steps"]
                if k:
                    # Reuse the first ordinate. The skill determines the horizontal position of each new waypoint.
                    y = trace[-1]["result"][0]
                    trace.append(
                        dict(
                            op=OPS[int(current_skills[j]) - UP], y=y, result=[y, abs(y)], stop=False
                        )
                    )
                trace[-1]["stop"] = bool(stops[j])
            # Only predicted stops receive a length. An exhausted route keeps its initial null
            # answer.
            stopped_rows = active_rows[stops]
            if len(stopped_rows):
                final_heights = np.array(
                    [records[i]["steps"][-1]["result"][1] for i in stopped_rows]
                ) / (200 if discrete else 1)
                lengths = 4.83 + heads.terminal(p[stopped_rows], final_heights).data[:, 0] / 3
                for i, predicted_length in zip(stopped_rows, lengths):
                    records[i]["answer"] = (
                        round(float(predicted_length) * 200)
                        if discrete
                        else float(predicted_length)
                    )
            active_rows = active_rows[~stops]
        return records, calls


def to_chain(record, discrete):
    """Translate a persisted prediction into a Chain and normalize continuous ordinates for the
    policy API.
    """
    steps = []
    for s in record["steps"]:
        y = s["y"] if discrete else s["y"] / 1.25
        d = Decision(word(OPS.index(s["op"]) + UP), ordinate(y))
        steps.append(ChainStep(d, row(*s["result"]), s["stop"]))
    return Chain(tuple(steps), None if record["answer"] is None else row(record["answer"]))
