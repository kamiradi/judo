# Copyright (c) 2025 Robotics and AI Institute LLC. All rights reserved.

"""MAP MPPI + parameter estimator: plan with the belief's most likely CoM as if it were the true one."""

import numpy as np

from baselines_com import SINGLE_GUESS, TUNED
from judo.belief import weighted_mode
from judo.controller.param_belief_controller import ParamBeliefController

NAME = "map"
DESCRIPTION = "Same filter; plans with the most likely CoM only (peak of a weighted kernel density over the CoMs)"
OVERRIDES = {**TUNED, **SINGLE_GUESS}


class MapController(ParamBeliefController):
    """Replaces the sampled plan guess with the CoM particle at the belief's density peak."""

    def _pre_optimization(self) -> None:
        super()._pre_optimization()
        belief = self.belief
        assert belief is not None
        self.plan_particles = np.asarray(belief.particles[weighted_mode(belief.particles, belief.weights)])[None, :]


CONTROLLER_CLS = MapController
