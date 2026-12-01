# Copyright (c) 2025 Robotics and AI Institute LLC. All rights reserved.

"""Lower bound: the full method with the CoM known, but touch never updates the position belief."""

from baselines_pos_com import blind

from baselines_pos_pose import KnownComMixin

NAME = blind.NAME
DESCRIPTION = "Full method with the CoM known, but the position belief stays at the prior (lower bound)"
OVERRIDES = dict(blind.OVERRIDES)


class KnownComBlindController(KnownComMixin, blind.BlindController):
    """Blind position belief, true CoM."""


CONTROLLER_CLS = KnownComBlindController
