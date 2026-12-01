# Copyright (c) 2025 Robotics and AI Institute LLC. All rights reserved.

"""Stage 3 baselines for the position-uncertainty condition with the pose goal (`--task pos_pose`).

The condition is the joint task (uncertain_pos_com_cylinder_push) with the CoM known: the same scene (rotating cart,
gripping pusher, floor friction), the same pose goal (position and yaw), the same starts, position prior and
observations (touch plus the cart's yaw and yaw rate from an IMU), and the same random true CoM offset per seed. Only
the CoM is no longer uncertain: every method's CoM belief is pinned to the true CoM (`KnownComMixin`), so its spread is
zero, the CoM update and the CoM information term are off, and the position particles propagate with the true CoM.
Same seed, same episode setup as in the combined condition (and the same start pose and true CoM as the CoM condition).

This replaces the old position task (uncertain_cylinder_push, `--task position`) for the paper. That one has a cart
that cannot rotate, a pusher that barely grips it and a position-only goal, so it is not the same task as the other two.

Each module mirrors the joint task's module of the same name (NAME, OVERRIDES), with the CoM pinned. The settings are
the joint task's TUNED, not retuned for this condition.
"""

from baselines_pos_com import SINGLE_GUESS, TUNED  # noqa: F401  (re-exported for the modules)
from baselines_pos_com.oracle_com import pin_com_to_truth

# Ladder order: the bounds, then the point-estimate planners, then the belief-averaged ones and the method.
ORDER = ["oracle", "blind", "certainty_equivalent", "map", "no_info", "ours"]


class KnownComMixin:
    """Pins the CoM belief to the true CoM whenever the belief is (re)created. Put it first in the bases."""

    def _init_belief(self, prior_mean) -> None:  # noqa: ANN001
        super()._init_belief(prior_mean)  # type: ignore[misc]
        pin_com_to_truth(self)  # type: ignore[arg-type]
