# Copyright (c) 2025 Robotics and AI Institute LLC. All rights reserved.

"""Standard MPPI + estimator: plan with the mean cart state (and the known CoM) as if it were the truth."""

from baselines_pos_com import certainty_equivalent

from baselines_pos_pose import KnownComMixin

NAME = certainty_equivalent.NAME
DESCRIPTION = "Same filter; plans with the mean cart state only (CoM known)"
OVERRIDES = dict(certainty_equivalent.OVERRIDES)


class KnownComCertaintyEquivalentController(KnownComMixin, certainty_equivalent.CertaintyEquivalentController):
    """Belief mean for the position; the CoM mean is the true CoM, since every CoM particle is it."""


CONTROLLER_CLS = KnownComCertaintyEquivalentController
