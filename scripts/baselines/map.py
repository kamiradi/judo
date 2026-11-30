# Copyright (c) 2025 Robotics and AI Institute LLC. All rights reserved.

"""MAP MPPI + state estimator: plan against the belief's most likely cart state as if it were the true cart.

Unlike the mean, the mode never sits between clusters of guesses (on a phantom cart), so this is the stronger
point-estimate baseline when touch leaves the belief multimodal.
"""

import numpy as np

from baselines import SINGLE_GUESS, TUNED
from judo.belief import weighted_mode
from judo.controller.belief_controller import BeliefAwareController

NAME = "map"
DESCRIPTION = "Same filter; plans against the belief's mode only (peak of a weighted kernel density over positions)"
OVERRIDES = {**TUNED, **SINGLE_GUESS}


class MapController(BeliefAwareController):
    """Replaces the sampled plan guess with the particle at the belief's density peak (position and velocity)."""

    def _pre_optimization(self) -> None:
        super()._pre_optimization()
        belief = self.belief
        assert belief is not None
        self.plan_particles = np.asarray(belief.particles[weighted_mode(belief.xy, belief.weights)])[None, :]


CONTROLLER_CLS = MapController
