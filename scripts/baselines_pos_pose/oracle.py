# Copyright (c) 2025 Robotics and AI Institute LLC. All rights reserved.

"""Upper bound: plan with the true cart state and the true CoM. Identical to the combined condition's oracle."""

from baselines_pos_com import oracle

NAME = oracle.NAME
DESCRIPTION = "Knows the true cart position (and the CoM, known in this condition); plans with them (upper bound)"
OVERRIDES = dict(oracle.OVERRIDES)
CONTROLLER_CLS = oracle.OracleController
