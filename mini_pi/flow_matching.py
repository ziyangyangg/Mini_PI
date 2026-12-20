"""Implement conditional flow matching with data at time zero and Gaussian noise at time one."""

from dataclasses import dataclass

from .autodiff import array, np
from .mini_pi_config import MiniPiConfig


@dataclass(frozen=True)
class FlowPair:
    """Group the interpolated action tensor, scalar time per example and supervised velocity."""

    noisy: object  # [B,K,A] Interpolated controls at the sampled times.
    time: object  # [B] One flow time per example, independent of the sensor clock.
    target_velocity: object  # [B,K,A] Gaussian noise minus data, zero on invalid entries.


@dataclass
class ConditionalFlow:
    """Construct linear data-to-noise paths while retaining independent noise on padded time
    steps.
    """

    config: MiniPiConfig  # Number of action rows, control channels and integration steps.

    def training_pair(self, actions, time_valid, control_valid, seed):
        """Sample one time per chunk and use demo actions only where both validity masks are true."""
        clean = np.asarray(actions, "f")
        noise = self.initial_noise(control_valid, seed)
        if clean.shape != noise.shape or time_valid.shape != clean.shape[:2]:
            raise ValueError("流训练窗口形状错误")
        rng = np.random.default_rng([seed, 7281])
        # Time zero is data and time one is noise. Avoid drawing a training time exactly at zero.
        flow_time = (0.001 + 0.999 * rng.beta(1.5, 1, size=len(clean))).astype("f")
        valid = time_valid[:, :, None] & control_valid[:, None, :]
        # On valid entries x(t) = (1-t) * data + t * noise. Its time derivative is noise - data.
        velocity = np.where(valid, noise - clean, 0.0)
        return FlowPair(noise - (1 - flow_time[:, None, None]) * velocity, flow_time, velocity)

    def initial_noise(self, control_valid, seed):
        """Draw independent standard normal entries and zero unavailable motor channels."""
        batch_size, motor_count = control_valid.shape
        if motor_count != self.config.action_dim:
            raise ValueError("控制维数错误")
        return (
            np.random.default_rng(seed).standard_normal(
                (batch_size, self.config.horizon, motor_count), dtype="f"
            )
            * control_valid[:, None, :]
        )

    def batch_time(self, batch, s):
        """Repeat one positive integration time over a batch without evaluating the endpoint at
        zero.
        """
        if not 0 < s <= 1:
            raise ValueError("查询时刻应在零和一之间，不含零")
        return np.full((batch,), s, "f")

    def euler_step(self, x, velocity, dt):
        """Take one negative Euler step and detach arrays to avoid retaining an inference graph."""
        if dt >= 0 or x.shape != velocity.shape:
            raise ValueError("检查积分符号和速度形状")
        return array(x) + dt * array(velocity)
