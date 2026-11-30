# Copyright (c) 2025 Robotics and AI Institute LLC. All rights reserved.

"""MAP MPPI + estimators: plan with the most likely cart state and the most likely CoM as if they were the truth.

Each belief's mode is taken separately, matching the factored belief b(x) b(theta).
"""

import numpy as np

from baselines_pos_com import SINGLE_GUESS, TUNED
from judo.belief import weighted_mode
from judo.controller.pos_com_belief_controller import PosComBeliefController

NAME = "map"
DESCRIPTION = "Same filters; plans with the modes of the position and CoM beliefs only (weighted kernel density peaks)"
OVERRIDES = {**TUNED, **SINGLE_GUESS}


class MapController(PosComBeliefController):
    """Replaces the sampled plan pair with the particles at the two beliefs' density peaks."""

    def _pre_optimization(self) -> None:
        super()._pre_optimization()
        assert self.belief is not None
        pos, com = self.belief.pos, self.belief.com
        self.plan_particles = np.asarray(pos.particles[weighted_mode(pos.xy, pos.weights)])[None, :]
        self.plan_coms = np.asarray(com.particles[weighted_mode(com.particles, com.weights)])[None, :]


CONTROLLER_CLS = MapController
