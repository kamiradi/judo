# Copyright (c) 2025 Robotics and AI Institute LLC. All rights reserved.

"""The full method with the CoM known: reward averaged over position guesses + the contact information term."""

from baselines_pos_com import ours

from baselines_pos_pose.no_info import KnownComController

NAME = ours.NAME
DESCRIPTION = "Full method: averaged reward over position guesses + contact information term (CoM known)"
OVERRIDES = dict(ours.OVERRIDES)
CONTROLLER_CLS = KnownComController
