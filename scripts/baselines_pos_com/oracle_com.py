# Copyright (c) 2025 Robotics and AI Institute LLC. All rights reserved.

"""Partial oracle: knows the CoM, filters the cart's position. Isolates what the position uncertainty costs."""

import numpy as np

from baselines_pos_com import TUNED
from judo.controller.pos_com_belief_controller import PosComBeliefController

NAME = "oracle_com"
DESCRIPTION = "Knows the true CoM (filter and plans use it); filters the position and averages over position guesses"
OVERRIDES = dict(TUNED)


def pin_com_to_truth(ctrl: PosComBeliefController) -> None:
    """Make every CoM particle the true CoM and never update it, so position particles propagate with the true CoM.

    Call right after the belief is (re)created. Before the first observation there is no true CoM in the metadata yet;
    the belief is re-created when the first observation window arrives, and pinned then.
    """
    true_com = ctrl.system_metadata.get("true_com")
    if true_com is None:
        return
    com = ctrl.belief.com  # type: ignore[union-attr]
    com.particles = np.tile(np.asarray(true_com, dtype=float), (com.num_particles, 1))
    com.weights = np.full(com.num_particles, 1.0 / com.num_particles)
    com.update = lambda *args, **kwargs: None  # type: ignore[method-assign]
    ctrl.belief._assign_coms()  # type: ignore[union-attr]


class OracleComController(PosComBeliefController):
    """Every CoM particle is the true CoM and is never updated, so position particles propagate with the true CoM."""

    def _init_belief(self, prior_mean: np.ndarray) -> None:
        super()._init_belief(prior_mean)
        pin_com_to_truth(self)


CONTROLLER_CLS = OracleComController
