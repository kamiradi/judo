# Copyright (c) 2025 Robotics and AI Institute LLC. All rights reserved.

"""Posterior sampling with ours' number of control sequences (K = 48) instead of the matched rollout budget.

A diagnostic, not a matched-compute baseline: it runs one tenth of the rollouts. It separates the two things
posterior_sampling changes relative to ours, the planning objective (one sampled pair vs. an average with info terms)
and the number of control sequences searched (480 vs. 48).
"""

from baselines_pos_com import TUNED

NAME = "posterior_sampling_k48"
DESCRIPTION = "Posterior sampling with ours' K = 48 control sequences (48 x 1 rollouts, a tenth of the budget)"
OVERRIDES = {**TUNED, "task.num_plan_particles": 1, "optimizer.num_rollouts": TUNED["optimizer.num_rollouts"]}
CONTROLLER_CLS = None
