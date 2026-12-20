"""Learn a small terminal-pose regressor and joint feedback gains from training demonstrations."""

from .autodiff import np
from .layers.activation_functions import gelu
from .layers.linear_and_embedding import linear
from .parameters import Parameters
from .training_loop import AdamW


def wrap(angle):
    """Wrap an angular displacement into [-pi,pi) so the first joint takes the short rotation."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def state_angles(s):
    """Recover both joint angles in radians from the observed sine and cosine channels."""
    return np.arctan2(s[..., 2:4], s[..., :2])


def polar(s):
    """Return target radius in metres and bearing in radians from the public planar target
    coordinates.
    """
    xy = s[..., 4:6]
    return np.linalg.norm(xy, axis=-1), np.arctan2(xy[..., 1], xy[..., 0])


class Feedback:
    """Predict a relative terminal posture with 66 network parameters and four fitted controller
    gains.
    """

    def __init__(self):
        """Create a reproducible radius-to-offset network and two gain slots per joint."""
        self.bank = Parameters(412)
        p = self.bank.param
        self.w = p("in", 1, 16)
        self.b = p("bias", 16, fill=0)
        self.out = p("out", 16, 2)
        self.base = p("offset", 2, fill=0)
        self.gains = np.zeros((2, 2))

    def predict_offsets(self, radius):
        """Map target radius to a pair of joint offsets in the canonical elbow orientation."""
        x = (np.asarray(radius, dtype="f").reshape(-1, 1) - 0.12) * 12
        return linear(gelu(linear(x, self.w, self.b)), self.out, self.base)

    def fit(self, episodes):
        """Fit terminal offsets and regress unsaturated controls against angle error and negative
        velocity.
        """
        radii, offsets = [], []
        # Each joint uses a 2 by 2 normal matrix and a two-element target product.
        gram = np.zeros((2, 2, 2))
        rhs = np.zeros((2, 2))
        for e in episodes:
            sign = 1 if e.instruction.endswith("+") else -1
            radius, bearing = polar(e.state[0])
            final = state_angles(e.state[-1])
            radii.append(radius)
            # Reflect the signed solutions into one frame relative to the target bearing.
            offsets.append([sign * wrap(final[0] - bearing), sign * final[1]])
            angle_error = final - state_angles(e.state)
            angle_error[:, 0] = wrap(angle_error[:, 0])
            for joint in range(2):
                # Saturation clips the linear feedback response. Use only interior commands for
                # gain fitting.
                keep = np.abs(e.controls[:, joint]) < 0.98
                features = np.stack((angle_error[:, joint], -e.state[:, 6 + joint]), axis=1)[keep]
                gram[joint] += features.T @ features
                rhs[joint] += features.T @ e.controls[keep, joint]
        for joint in range(2):
            # Solve the two normal equations for proportional and velocity gains, one joint at a
            # time.
            a, b = gram[joint, 0]
            c, d = gram[joint, 1]
            if a * d - b * c <= 1e-8:
                raise ValueError("增益估计秩不足")
            self.gains[joint] = np.array([[d, -b], [-c, a]]) @ rhs[joint] / (a * d - b * c)
        opt = AdamW(0.025, 0.0)
        targets = np.asarray(offsets, "f")
        losses = []
        for i in range(900):
            for w in self.bank.items.values():
                w.grad = None
            diff = self.predict_offsets(radii) - targets
            loss = (diff * diff).mean()
            opt.learning_rate = 0.025 * (1 - 0.9 * i / 900)
            opt.backward(loss)
            opt.update(self.bank.items)
            if i in (0, 99, 449, 899):
                losses.append(float(loss.data))
        return losses

    def action(self, state, skill):
        """Use the decoded skill sign and current joint errors to produce two bounded motor
        commands.
        """
        if skill not in (5, 6, 7, 8):
            return np.zeros(2)
        sign = 1 if skill in (5, 7) else -1
        radius, bearing = polar(state)
        # Restore the decoded elbow sign and rotate back to the observed target bearing.
        target = sign * self.predict_offsets(radius).data[0] + np.array([bearing, 0])
        angle_error = target - state_angles(state)
        angle_error[0] = wrap(angle_error[0])
        return np.clip(self.gains[:, 0] * angle_error - self.gains[:, 1] * state[6:8], -1, 1)
