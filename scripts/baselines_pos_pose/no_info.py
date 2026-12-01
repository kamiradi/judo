# Copyright (c) 2025 Robotics and AI Institute LLC. All rights reserved.

"""Expected-reward MPPI: average the task reward over position guesses (CoM known), no information term."""

from baselines_pos_com import no_info

from baselines_pos_pose import KnownComMixin
from judo.controller.pos_com_belief_controller import PosComBeliefController

NAME = no_info.NAME
DESCRIPTION = "Same filter; averages the task reward over position guesses (CoM known), no info term"
OVERRIDES = dict(no_info.OVERRIDES)


class KnownComController(KnownComMixin, PosComBeliefController):
    """The stock joint-task controller with the CoM pinned to the truth."""


CONTROLLER_CLS = KnownComController
