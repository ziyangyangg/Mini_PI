"""Train with hand-written AdamW and serialize weights and optimizer state to pickle-free NPZ
files.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from json import dumps, loads

from .autodiff import np
from .latent_dynamics import ConditionedWindow
from .layers.normalization_and_regularization import decay_weight
from .mini_pi_config import MiniPiConfig
from .mini_pi_policy import MiniPi
from .training_objectives import Stage


@dataclass
class AdamW:
    """Track update counts per parameter so the late-added expert starts with fresh moment
    estimates.
    """

    learning_rate: float  # Current step size before moment normalization.
    weight_decay: float  # Decoupled shrinkage rate for matrix parameters.
    clip: float = 1.0  # Maximum global gradient norm within one update.
    m: dict = field(default_factory=dict)  # First gradient moment by stable parameter name.
    v: dict = field(default_factory=dict)  # Second raw gradient moment by parameter name.
    count: dict = field(default_factory=dict)  # Number of actual updates used for bias correction.

    def zero_grad(self, model):
        """Clear parameter gradients without changing running moments or step counters."""
        for w in model.named_parameters(Stage.POSTTRAIN).values():
            w.grad = None

    def backward(self, loss):
        """Check for a finite scalar loss before invoking the local reverse-mode engine."""
        if not np.isfinite(loss.data).all():
            raise FloatingPointError("非有限损失")
        loss.backward()

    def update(self, params):
        """Clip the joint gradient norm, update bias-corrected moments and decay matrices. Return
        the unclipped norm.
        """
        active = {
            name: parameter for name, parameter in params.items() if parameter.grad is not None
        }
        if not active:
            raise ValueError("没有梯度可更新")
        norm = float(
            sum(float((parameter.grad * parameter.grad).sum()) for parameter in active.values())
            ** 0.5
        )
        if not np.isfinite(norm):
            raise FloatingPointError("梯度非有限")
        # Use a single multiplier to clip the group without changing its gradient direction.
        factor = min(1.0, self.clip / (norm + 1e-12))
        for name, parameter in active.items():
            gradient = (parameter.grad * factor).astype(parameter.data.dtype)
            # The step counter belongs to this parameter, including experts added after
            # pretraining.
            update_count = self.count[name] = self.count.get(name, 0) + 1
            # The first and second raw moments use beta1 = 0.9 and beta2 = 0.999.
            first_moment = self.m[name] = 0.9 * self.m.get(name, 0.0) + 0.1 * gradient
            second_moment = self.v[name] = (
                0.999 * self.v.get(name, 0.0) + 0.001 * gradient * gradient
            )
            if len(parameter.shape) >= 2:
                parameter.data[...] = decay_weight(
                    parameter.data, self.weight_decay, self.learning_rate
                )
            parameter.data -= (
                self.learning_rate
                * (first_moment / (1 - 0.9**update_count))
                / (np.sqrt(second_moment / (1 - 0.999**update_count)) + 1e-8)
            )
        return norm

    def step(self, model, stage):
        """Update only active parameters belonging to the current training stage."""
        return self.update(model.named_parameters(stage))


def train_stage(model, batches, optimizer, stage, seed):
    """Run zeroing, forward evaluation, backpropagation and optimization for each batch and yield
    its losses.
    """
    for index, batch in enumerate(batches):
        optimizer.zero_grad(model)
        if isinstance(batch, ConditionedWindow):
            losses = model.compute_loss(batch.window, stage, seed + index, context=batch.context)
        else:
            losses = model.compute_loss(batch, stage, seed + index)
        optimizer.backward(losses.total)
        optimizer.step(model, stage)
        yield losses


def save_checkpoint(path, model, optimizer, stage, step):
    """Store stage, model configuration, parameters, codec merges, training statistics and Adam
    moments.
    """
    meta = dict(
        version=1,
        config=asdict(model.config),
        stage=stage.value,
        step=step,
        lr=optimizer.learning_rate,
        wd=optimizer.weight_decay,
        clip=optimizer.clip,
        count=optimizer.count,
        merges=model.fast.merges,
        extra=getattr(model, "extra", {}),
    )
    # Prefixes p, m and v distinguish weights from the two optimizer moment tables.
    data = {"p." + k: w.data for k, w in model.named_parameters(stage).items()}
    for group in ("m", "v"):
        data.update({group + "." + k: v for k, v in getattr(optimizer, group).items()})
    with open(path, "wb") as f:
        np.savez_compressed(f, metadata=dumps(meta), **data)


def load_checkpoint(path):
    """Rebuild model and optimizer by parameter name, checking shapes and finite values before
    loading weights.
    """
    with np.load(path, allow_pickle=False) as z:
        meta = loads(str(z["metadata"]))
        if meta["version"] != 1:
            raise ValueError("检查点版本不支持")
        model = MiniPi(MiniPiConfig(**meta["config"]))
        stage = Stage(meta["stage"])
        model.initialize(stage, 0)
        model.fast.merges = [tuple(pair) for pair in meta["merges"]]
        model.extra = meta["extra"]
        params = model.named_parameters(stage)
        if {k[2:] for k in z if k.startswith("p.")} != set(params):
            raise ValueError("检查点参数集合不匹配")
        opt = AdamW(meta["lr"], meta["wd"], meta["clip"])
        opt.count = meta["count"]
        for k, w in params.items():
            data = z["p." + k]
            if w.shape != data.shape or not np.isfinite(data).all():
                raise ValueError(k)
            w.data[...] = data
            if k in opt.count:
                opt.m[k], opt.v[k] = z["m." + k], z["v." + k]
        return model, opt, stage, meta["step"]
