"""Define public route questions, shared skill IDs and the integer grid resolution."""

from dataclasses import dataclass

from mini_pi.route_dynamics import DOWN, OVER, UP, WITHIN, Values, row, word
from mini_pi.tensor_contracts import Observation, Question

EXIT = 7
TASK = 8
NAMES = {UP: "UP", DOWN: "DOWN", WITHIN: "WITHIN", OVER: "OVER", EXIT: "EXIT"}
DIRECTIONS = (UP, DOWN)
# Integer codes are expressed in units of one two-hundredth of a route coordinate.
GRID = 200


@dataclass(frozen=True)
class Problem:
    """Represent a question by horizontal spacing p and public path-length budget."""

    p: float  # Horizontal distance from each endpoint to its nearest turn.
    budget: float  # Length threshold that determines the required checkpoint.

    def question(self) -> Question:
        """Encode only the two public scalars and the route prompt with a disabled camera
        placeholder.
        """
        obs = Observation(
            Values((1, 1, 1, 1, 3), (0, 0, 0)), row(0), row(self.p, self.budget), row(1, 1), row(1)
        )
        return Question(obs, word(TASK))
