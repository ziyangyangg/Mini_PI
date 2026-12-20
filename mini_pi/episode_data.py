"""Collect, label, split and normalize native Reacher episodes before creating skill-aligned
windows.
"""

from __future__ import annotations

from dataclasses import dataclass

from .autodiff import np
from .tensor_contracts import Observation, Question, Tokens, TrainingWindow


@dataclass(frozen=True)
class Episode:
    """Store one trajectory with each image and state measured before its matching control is
    applied.
    """

    group_id: str  # Reset identifier shared by both elbow solutions.
    episode_id: str  # Unique trajectory ID including elbow orientation.
    embodiment: str  # Environment ID defining sensor and actuator order.
    instruction: str  # Goal text available to the high-level policy.
    time_seconds: object  # [T] Observation times in seconds before control.
    rgb: object  # [T,V,H,W,3] Unscaled camera bytes.
    state: object  # [T,10] Native Reacher observations before each step.
    controls: object  # [T,2] Original bounded motor commands.
    units: tuple  # Names of motor channels in array order.
    succeeded: bool  # Whether the terminal distance met the demonstration threshold.


@dataclass(frozen=True)
class Segment:
    """Label a half-open interval [start,end) with a skill and the event that defined the
    boundary.
    """

    start: int  # First frame belonging to this skill.
    end: int  # First frame outside this skill, possibly the episode length.
    subtask: str  # Movement or hold label with the requested elbow sign.
    evidence: str  # Event rule used to annotate the transition.


@dataclass(frozen=True)
class TrainingStatistics:
    """Hold per-channel training quantiles shared by the offline dataset and the online adapter."""

    state_low: object  # [S] Per-sensor lower normalization bound.
    state_high: object  # [S] Upper bound with protection for constant channels.
    action_low: object  # [A] Lower control bound used to restore motor commands.
    action_high: object  # [A] Upper bound from the training partition only.


def collect_episode(task, seed, *, env=None, elbow=1, steps=32):
    """Use the two inverse-kinematics solutions and joint feedback to demonstrate a native Reacher
    task.
    """
    if task != "Reacher-v5" or elbow not in (-1, 1) or not 1 <= steps <= 50:
        raise ValueError("当前自采器支持原生 Reacher-v5 的两个肘部方向")
    owns_environment = env is None
    if owns_environment:
        from .reacher_simulator import open_reacher

        env = open_reacher()
    try:
        initial, _ = env.reset(seed=seed)
        # The target is a position in metres, expressed in the plane of the two links.
        x, y = initial[4:6]
        # Read both link lengths from the native body offsets without modifying the scene.
        robot = env.unwrapped
        upper_length, lower_length = [
            float(np.linalg.norm(robot.model.body(n).pos[:2])) for n in ("body1", "fingertip")
        ]
        # The cosine rule gives the elbow magnitude. Its sign selects one of the two solutions.
        elbow_angle = elbow * np.arccos(
            np.clip(
                (x * x + y * y - upper_length * upper_length - lower_length * lower_length)
                / (2 * upper_length * lower_length),
                -1,
                1,
            )
        )
        elbow_angle = np.clip(elbow_angle, -2.98, 2.98)
        shoulder_angle = np.arctan2(y, x) - np.arctan2(
            lower_length * np.sin(elbow_angle), upper_length + lower_length * np.cos(elbow_angle)
        )
        goal = np.array([shoulder_angle, elbow_angle])
        states, actions, images = [], [], []
        obs = initial
        for k in range(steps):
            angle_error = goal - robot.data.qpos[:2]
            angle_error[0] = (angle_error[0] + np.pi) % (2 * np.pi) - np.pi
            # Feedback gains map angular error (rad) and joint velocity (rad/s) to bounded
            # controls.
            command = np.clip(1.25 * angle_error - 0.15 * robot.data.qvel[:2], -1, 1)
            # Store the view and state before stepping, so neither can encode the next
            # observation.
            images.append(env.render().copy())
            states.append(obs.copy())
            actions.append(command.copy())
            obs, _, done, truncated, _ = env.step(command)
            if done or truncated:
                break
        reset_group = f"reacher-{seed}"
        instruction = "elbow+" if elbow > 0 else "elbow-"
        return Episode(
            reset_group,
            reset_group + instruction,
            task,
            instruction,
            np.arange(len(actions)) * robot.dt,
            np.asarray(images, dtype=np.uint8)[:, None],
            np.asarray(states, "f"),
            np.asarray(actions, "f"),
            ("motor0", "motor1"),
            bool(np.linalg.norm(obs[-2:]) <= 0.03),
        )
    finally:
        if owns_environment:
            env.close()


def annotate_episode(episode):
    """Start holding at the first frame within 3 cm of the target with joint speed at most 1
    rad/s.
    """
    sign = episode.instruction[-1]
    distance = np.linalg.norm(episode.state[:, -2:], axis=1)
    speed = np.linalg.norm(episode.state[:, 6:8], axis=1)
    # Both distance and joint speed must pass at the same frame before the skill can change.
    found = np.flatnonzero((distance <= 0.03) & (speed <= 1.0))
    boundary = int(found[0]) if len(found) else len(distance)
    return [
        Segment(i, j, op + sign, "首次同时满足距离≤0.03米且关节角速度范数≤1弧度每秒")
        for i, j, op in [(0, boundary, "move"), (boundary, len(distance), "hold")]
        if i < j
    ]


def split_by_origin(episodes, seed):
    """Split by reset ID so both elbow directions of a physical scene stay in the same partition."""
    ids = sorted({e.group_id for e in episodes})
    if len(ids) < 3:
        raise ValueError("至少需要三个独立初态")
    np.random.default_rng(seed).shuffle(ids)
    # Hold out one sixth of the reset groups for validation and another sixth for testing.
    held_out_groups = max(1, len(ids) // 6)
    groups = dict(
        train=ids[2 * held_out_groups :],
        validation=ids[held_out_groups : 2 * held_out_groups],
        test=ids[:held_out_groups],
    )
    return {k: [e for e in episodes if e.group_id in v] for k, v in groups.items()}


def fit_statistics(train):
    """Estimate 1st and 99th percentiles from training trajectories and protect constant channels."""
    if not train or len({e.embodiment for e in train}) != 1:
        raise ValueError("统计量要求同一本体的非空训练集")
    bounds = []
    for key in ("state", "controls"):
        a = np.concatenate([getattr(e, key) for e in train])
        if not np.isfinite(a).all():
            raise ValueError("轨迹含非有限数值")
        # Compute channel bounds over time and training episodes, retaining the feature axis.
        lo, hi = np.quantile(a, [0.01, 0.99], axis=0).astype("f")
        bounds.extend([lo, np.where(hi - lo > 1e-6, hi, lo + 1e-6)])
    return TrainingStatistics(*bounds)


def normalize(x, lo, hi):
    """Rescale each channel from its fitted interval to [-1,1] and clip out-of-range observations."""
    return np.clip(2 * (x - lo) / (hi - lo) - 1, -1, 1).astype("f")


def tokenize_text(text, length):
    """Map task phrases to atomic IDs, use UTF-8 bytes for other text and reserve room for EOS."""
    # Token IDs 0, 1 and 2 are reserved for padding, BOS and EOS respectively.
    names = {
        s: i + 3
        for i, s in enumerate(("elbow+", "elbow-", "move+", "move-", "hold+", "hold-", "route"))
    }
    ids = np.zeros((len(text), length), int)
    for i, s in enumerate(text):
        code = [names[s]] if s in names else [b + 16 for b in s.encode("utf8")]
        if len(code) + 1 > length:
            raise ValueError("文本超出容量，禁止静默截断")
        ids[i, : len(code) + 1] = code + [2]
    return Tokens(ids, ids != 0)


def make_windows(episode, labels, stats, config):
    """Pair the current observation with up to K controls from the same skill. Mask any padded
    tail.
    """
    frames = len(episode.controls)
    if (
        len(episode.time_seconds) != frames
        or len(episode.rgb) != frames
        or len(episode.state) != frames
        or np.any(np.diff(episode.time_seconds) <= 0)
    ):
        raise ValueError("观测动作未对齐或时间未递增")
    if (
        not labels
        or labels[0].start != 0
        or labels[-1].end != frames
        or any(a.end != b.start for a, b in zip(labels, labels[1:]))
    ):
        raise ValueError("技能必须完整连续覆盖回合")
    cfg = config
    if episode.state.shape[1] != cfg.state_dim or episode.controls.shape[1] != cfg.action_dim:
        raise ValueError("状态、动作与配置不符")
    state = normalize(episode.state, stats.state_low, stats.state_high)
    controls = normalize(episode.controls, stats.action_low, stats.action_high)
    text = tokenize_text([episode.instruction], cfg.goal_tokens)
    for segment in labels:
        if not 0 <= segment.start < segment.end <= frames:
            raise ValueError("空区间或越界")
        skill_tokens = tokenize_text([segment.subtask], cfg.subtask_tokens)
        for t in range(segment.start, segment.end):
            obs = Observation(
                episode.rgb[t : t + 1],
                np.ones((1, cfg.cameras), bool),
                state[t : t + 1],
                np.ones((1, cfg.state_dim), bool),
                np.ones((1, cfg.action_dim), bool),
            )
            actions = np.zeros((1, cfg.horizon, cfg.action_dim), "f")
            # Only this many controls belong to the current skill. The rest stay zero and masked.
            valid_steps = min(cfg.horizon, segment.end - t)
            actions[0, :valid_steps] = controls[t : t + valid_steps]
            yield TrainingWindow(
                Question(obs, text),
                skill_tokens,
                actions,
                np.arange(cfg.horizon)[None, :] < valid_steps,
            )
