# Copyright (c) 2025 Robotics and AI Institute LLC. All rights reserved.

"""MAP MPPI + estimator: plan with the most likely cart state (and the known CoM) as if it were the truth."""

from baselines_pos_com import map as map_baseline

from baselines_pos_pose import KnownComMixin

NAME = map_baseline.NAME
DESCRIPTION = "Same filter; plans with the position belief's mode only (weighted kernel density peak; CoM known)"
OVERRIDES = dict(map_baseline.OVERRIDES)


class KnownComMapController(KnownComMixin, map_baseline.MapController):
    """Position mode; the CoM mode is the true CoM, since every CoM particle is it."""


CONTROLLER_CLS = KnownComMapController
