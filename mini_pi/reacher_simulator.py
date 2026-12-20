"""Open the installed Reacher environment with its original MuJoCo physics and camera."""


def open_reacher():
    """Create a Reacher-v5 environment that returns 32 by 32 RGB frames on render."""
    import gymnasium as gym

    return gym.make("Reacher-v5", render_mode="rgb_array", width=32, height=32)
