# Dynamics-uncertainty experiments: options and parked plans

The active plan is an unknown **centre of mass** (CoM) with a goal **position and angle**. It is implemented in
`judo/tasks/uncertain_com_cylinder_push.py`. The two plans below are parked, kept for later.

## Probe findings that apply to every option
These come from in-memory MuJoCo 3.6 simulations.

- **In `cylinder_push.xml` the cart's mass distribution can't matter.** The cart only slides in x and y, and it floats
  5 cm above the floor, so there is no floor friction.
- **Changing `body_mass` at runtime does nothing until `mujoco.mj_setConst(model, data)` is called.** The joint-space
  mass matrix is cached in `dof_M0`.
- **Changing `body_ipos` (the CoM) at runtime is silently ignored if the model was compiled with the CoM at the body
  origin.**
  - The compiler then marks the body as "simple" and leaves the slide–yaw coupling out of the mass matrix's sparsity
    pattern. `mj_setConst` cannot fix that.
  - The fix is to compile the base model with a small (1 mm) CoM offset.
- **`mj_setConst` costs about 0.5 ms for 480 models**, so setting per-rollout parameters every planning step is cheap.
- **`MJRolloutBackend` keeps one `MjModel`/`MjData` per rollout thread, and `mujoco.rollout` accepts a list of
  models.** Each rollout can therefore get its own parameters without changing judo's core.

## Parked plan A: unknown mass, push to goal
- **Unknown parameter:** θ = log cart mass, uniform on [0.25, 4] kg, using today's scene.
  - The sim draws the true mass from the same prior.
  - The pusher and cart states are observed with noise.
- **Physics probe:** after the same push and release, the cart coasts 0.05 / 0.09 / 0.19 / 0.34 / 0.53 m at
  0.25 / 0.5 / 1 / 2 / 4 kg. With viscous joint damping b = 4 this follows d = m·v/b.
- **Success:** the cart is *settled*, within 0.3 m of the goal and slower than 0.05 m/s, within 15 s. Passing through
  the goal no longer counts.
  - **Metrics:** time to settle, number of overshoots (entering the goal radius and leaving it without settling), and
    time to identify the mass.
  - **Tuned settings:** chosen by success, with time to settle as the tie-break.
  - **Why the metric doesn't bias behaviour:** the controller never sees the success test. How much it probes is set
    by `w_info` and the gate, through the reward.
- **Code:** reuses the generic parameter belief, the dynamics energy and the parameter-belief controller written for
  the CoM task, with d = 1.
  - Visualisation: a non-colliding ruler beside the arena, ticked at 0.25/0.5/1/2/4 kg, with the mass guesses drawn as
    weighted discs on it.
- **Weakness:** feedback can correct a wrong mass, so gaps between methods would show mostly as time and overshoots,
  not as failures.

## Parked plan B: unknown mass, poke and strike (Aoyama-style)
Everything in A, plus a task subclass that changes the following.

- **Pusher reach:** limited with joint ranges, so the goal is out of reach. Once released, the cart cannot be corrected.
- **Cart damping:** lowered to about 1, and the pusher's actuator gain raised, so strikes can travel far enough.
- **Reset:** the cart starts within reach and the goal is outside it.
- **Reward:** scores the predicted resting point x_T + (m/b)·v_T, which is exact for a freely coasting viscous slider.
  - It is needed because the coast takes about m/b seconds, longer than the 1 s horizon.
  - Each guess uses its own mass, so per-guess masses must be passed to `belief_reward`.
  - The pusher-proximity term is dropped or reduced.
- **Success:** the cart comes to rest inside the goal radius.
- **Calibration:** the prior must narrow to about 0.5–2 kg. The required release speed v = b·d/m varies 16× over
  0.25–4 kg, so the lightest carts would need impossible speeds.
- **Optional extra baseline:** a scripted poke, a least-squares mass estimate, then a computed strike. This is a
  hand-designed "system ID, then act" competitor.
- **Cost:** about 30–50% more code than A, with higher calibration risk.
- **Upside:** a wrong mass at release means failure, so this option should give the clearest gap between planning
  without the information term and the full method.

## Joint task: unknown position and CoM (`uncertain_pos_com_cylinder_push`), implemented
The goal is the CoM task's goal pose. The latent is both the cart's position (as in the position task) and its CoM
offset (as in the CoM task). Run it with `--task pos_com`; the baselines are in `scripts/baselines_pos_com/`.

**Design choices** (alternatives in brackets):
- **What the cart reveals:** touch plus an on-board IMU (yaw and yaw rate, noisy). Cart x and y are never observed.
  [Touch alone can't give the goal angle: the cart is a disc. Observing the full pose would remove the position
  uncertainty.]
- **Touch sensor:** fires when the true surface gap at the post-step state is within `contact_tol` (5 mm), and reports
  the point on the pusher's rim facing the cart (plus noise). This is the filter's own observation model applied to the
  true state. MuJoCo's contact list was unusable here: it is one step stale after `mj_step`, and with the cart on a
  frictional floor the push is a series of kicks that chatter by a few mm, so the list dropped out at real penetrations.
  Each false "no contact" penalised exactly the hypotheses in contact, and the filter lost the cart.
- **Factored belief** b(z, θ) ≈ b(z)·b(θ) (`judo/belief/pos_com_belief.py`):
  - position particles with the contact energy
  - CoM particles with the dynamics energy on the yaw features only
  - each position particle is propagated with a CoM drawn from the CoM belief
  - the CoM update uses the position mean as its plug-in pre-step position

  [One particle set over (z, θ) would deplete the CoM dimension on every contact resample, unless it had ~1000+
  particles, each with its own MjModel.]
- **Gate:** the CoM filter updates only while position std < `localized_std` (0.03 m). It is not latched. A sideways
  position error and a sideways CoM offset give the same torque, so an ungated update fits a CoM that compensates for
  the position error. `localized_std = inf` is the `ungated` ablation.
- **Info terms:** `w_info_pos`·IG(contact) is on while the position std > `info_gate_std`. `w_info_com`·IG(yaw
  dynamics) is on only while localized and while the CoM std > `com_info_gate_std`. So the planner first localizes,
  then identifies, and values only information the filter will use.
- **Plan hypotheses:** M (position, CoM) pairs drawn independently from the two marginals. K×M = 48×10 at the
  defaults, between the position task's 32×15 and the CoM task's 96×5.
- **What a single straight push identifies:** only the CoM's offset across the push line (from the turning). The
  offset along the line needs pushes in other directions, which the information term should value.

**Staging:**
- **Gate (implementation check only):** 1 seed each of ours, oracle and blind.
- **Stage 1:** `POS_COM_STAGE_1`, one parameter at a time.
- **Stage 2:** a grid over the stage 1 movers × K×M. Fill in `POS_COM_STAGE_2` and then `TUNED` in
  `scripts/baselines_pos_com/__init__.py`.
- **Stage 3:** 12 entries:
  - **bounds:** oracle, oracle_position, oracle_com, blind
  - **standard baselines:** certainty_equivalent, map, posterior_sampling, no_info
  - **method ablations:** no_pos_info, no_com_info, ungated
  - **ours**

**Known failure mode (seen while checking the implementation):** each push is a series of kicks that the particles'
own simulations don't reproduce exactly. The position belief can collapse a few cm off and then lose a cart that slides
away between kicks: a "phantom cart", as in the position task. Process noise 0.005/0.01 did not clearly help on 6
seeds, and stage 1 sweeps it.

**Expectation:** separation will most likely come from the position part (hard starts), as in the position task. The
CoM part may add little, as in the CoM task. Under the fixed ~480-rollout budget some loss against the single-latent
tasks is expected and accepted.

**Results so far** (all runs in `out/ablations/`):
- **Oracle control check, stage 0** (`20261129-215411_pos_com_stage0`, 10 seeds; `20261129-221351_pos_com_stage0`,
  30 s). Turning the cart at the goal looked slow when watched live. Was the episode length or the pusher-proximity
  term limiting the oracle?
  - The oracle solves 9/10 in 15 s. Every success comes by 10.2 s, and 30 s changes nothing.
  - The one failure (seed 6) ends far from the goal, so it isn't a turn stalled at the goal.
  - Without the proximity term the pusher never reaches the cart (0/10), even with a 2 s horizon. The term stays.
  - At 0.5 the oracle still solves 9/10, slightly slower.
- **Gate, 1 seed, 30 s** (`20261129-222726_pos_com_stage3`): wiring confirmed.
  - Ours: localized at 1.4 s, CoM identified at 4.6 s, success at 7.3 s.
  - Oracle: success at 4.8 s.
  - Blind: lost the cart and failed.
- **Stage 1, 10 seeds, 30 s** (`20261129-234815_pos_com_stage1`): read success_time <= 15 s for the 15 s result.
  - **Most settings are within noise.** Paired against the default at 15 s, every setting wins or loses at most 2 seeds
    net.
  - **Clear negatives:**
    - temperature 0.2: solves 2/10 and loses 4 seeds.
    - num_particles 30: loses the cart 3 times (phantom carts).
  - **Possible positives:**
    - w_pusher_proximity 0.5: 7/10 at 15 s, 9/10 at 30 s.
    - w_info_pos 25: 5/10 at 15 s, 8/10 at 30 s.
    - num_particles 300: 7/10, the fastest, with a median success time of 6.8 s.
  - **Failures are mostly control failures.** In almost every failure the belief ends within ~1 cm of the cart. Most
    failures end away from the goal rather than stuck on the angle at the goal. Seed 6 is solved by only 2 of 21
    settings, and the oracle fails it too.
  - **The time limit binds for ours but not for the oracle.** Ours has a median success time of ~9-10 s, against ~5 s
    for the oracle, because localizing comes first. 30 s adds up to 3 successes per setting.
- **Limitation (accepted 2026-11-30): learning the CoM barely matters in this task.**
  - With localized_std 0.01 the gate never opens, because the position std floors at ~0.015 m. The CoM stays at its
    prior, yet this setting solves 7/10. With the default gate the CoM error falls to 0.01-0.10 m.
  - w_info_com 0 and 5 make no difference.
  - The likely reason: replanning every 0.04 s with the yaw observed corrects model error through feedback. Some
    model errors don't need to be adapted to online.
  - This matches the CoM task: the oracle beat blind, but no filtering method recovered that gap.
  - Not pursued: a wider true CoM range (com_radius 0.2) or a reshaped prior. Changing only the belief prior wouldn't
    change how much the CoM matters.
- **Stage 2:** `POS_COM_STAGE_2`, defined in `scripts/ablate_uncertain_push.py`. The grid is w_pusher_proximity
  {0.5, 2} × w_info_pos {10, 25} × num_particles {100, 300} × K×M {48×10, 32×15}. 16 configs, 20 seeds, run at 30 s.
- **Time limit for the paper:** not yet decided. All three tasks should share one limit. If it is 30 s, re-run the
  position and CoM stage 3 at 30 s. The position task needs re-running anyway once it gets the yaw goal.
- **Stage 2, 20 seeds, 30 s** (`20261130-014635_pos_com_stage2`, 16 configs):
  - **w_pusher_proximity 0.5 is the one clear mover.** Pooled over the grid it solves 119/160 (74%), against 85/140
    (61%) at 2.0. The top 7 cells all use 0.5.
  - **The other parameters are small effects.** Pooled success:
    - w_info_pos 25: 106/160, against 98/140 at 10.
    - num_particles 300: 107/160, against 97/140 at 100.
    - K×M 32×15: 105/160, against 99/140 at 48×10.
  - **Best cells:**
    - proximity 0.5 / w_info_pos 25 / 100 particles / 48×10: 17/20 at 30 s, 13/20 at 15 s, 7/1 paired against the
      defaults, 9/11 hard starts.
    - The same with w_info_pos 10: 17/20 and 13/20, 6/0.
    - The defaults: 11/20 and 10/20, 4/11 hard starts.
  - **TUNED** (in `scripts/baselines_pos_com/__init__.py`): the first of those two. Ranked by successes at 30 s, then
    at 15 s, then paired wins minus losses, then median time to success. It is a tie with w_info_pos 10 up to the median
    time (10.8 vs 11.3 s), so read the info-term weight as a weak choice.
  - **Caveat:** stage 3 uses seeds 0–29, and tuning used seeds 0–19. Only ours was tuned.
- **Stage 3, 30 seeds, 30 s** (`20261130-024440_pos_com_stage3`, 12 baselines, ~480 rollouts each). Paired wins and
  losses are against ours. p is an exact two-sided sign test. "Hard" means position prior error > 0.5 m (17 of the 30
  seeds).

  | Baseline | by 30 s | by 15 s | W/L vs ours (30 s) | Hard starts (30 s) | Median time to success |
  |---|---|---|---|---|---|
  | Oracle (knows position + CoM) | 29/30 | 28/30 | 6/0 (p 0.03) | 16/17 | 7.0 s |
  | Oracle position (knows position, filters CoM) | 27/30 | 20/30 | 7/3 | 16/17 | 8.8 s |
  | Oracle CoM (knows CoM, filters position) | 24/30 | 21/30 | 5/4 | 13/17 | 10.3 s |
  | Blind | 0/30 | 0/30 | 0/23 | 0/17 | — |
  | Certainty equivalent (means) | 18/30 | 15/30 | 2/7 (p 0.18) | 7/17 | 8.2 s |
  | MAP (modes) | 16/30 | 12/30 | 2/9 (p 0.07) | 8/17 | 9.1 s |
  | Posterior sampling | **26/30** | **23/30** | 5/2 (p 0.45) | 14/17 | 9.6 s |
  | No info terms (λ = 0) | 17/30 | 15/30 | 0/6 (p 0.03) | 7/17 | 10.3 s |
  | No contact info | 19/30 | 15/30 | 2/6 | 9/17 | 10.5 s |
  | No CoM info | 25/30 | 19/30 | 3/1 | 14/17 | 10.2 s |
  | Ungated | 19/30 | 15/30 | 2/6 | 8/17 | 10.6 s |
  | **Ours** | **23/30** | **18/30** | — | 11/17 | 10.8 s |

  - **The information term helps, through contact.**
    - Ours beats λ = 0 on 6 seeds and loses none at 30 s (p 0.03). At 15 s it is 4/1, which is not significant.
    - Dropping only the contact term loses 6/2. Dropping only the CoM term changes nothing (3/1 the other way), in line
      with the CoM limitation above.
  - **Averaging over the belief alone does not beat the point estimates (H1 not supported here).** λ = 0 (17/30) ties
    certainty equivalence (18/30) and MAP (16/30). Ours beats those only with the information term on.
  - **Posterior sampling is the strongest non-oracle method: 26/30, and 23/30 by 15 s.**
    - It is ahead of ours on 5 seeds and behind on 2. The difference is not significant, but it points the wrong way.
    - The CoM task's stage 3 showed the same: posterior sampling was its best non-oracle method.
    - Likely reasons:
      - On the same budget it searches 10× more control sequences (480 × 1 vs 48 × 10), in a task that stage 1 showed
        to be control-limited.
      - Redrawing a guess every step already explores.
    - Untested: ours at a matched number of control sequences (480 × 10 is 10× the compute), or posterior sampling at
      48 sequences.
  - **The gate mainly improves the CoM estimate.**
    - Ungated: final CoM error 0.076 m on average, against 0.035 m for ours.
    - Success: 19/30 vs 23/30 (2/6, p 0.29), not significant.
  - **Position uncertainty is what costs success.**
    - Knowing the position (oracle position, 27/30) is worth more than knowing the CoM (oracle CoM, 24/30). Ours is at
      23/30.
    - The gap to the oracle is on hard starts: ours 11/17, the oracle 16/17.
  - **Time:** ours goes from 18/30 by 15 s to 23/30 by 30 s, while the oracle goes from 28 to 29. Localizing first is
    what costs time.
  - **Caveats:**
    - Tuning used seeds 0–19, and only ours was tuned. All baselines share TUNED's pusher-proximity and particle
      settings.
    - The oracle's "lost belief" count is meaningless: its beliefs run for logging only.
  - **Posterior sampling diagnostic** (`20261130-125324_pos_com_stage3`, `posterior_sampling_k48`): run at ours' K = 48
    control sequences (48 × 1, a tenth of the rollouts), it still gets 26/30 at 30 s (19/30 by 15 s) and is ahead of
    ours 5/2. So the extra control sequences only buy speed; they don't explain the lead. Left out of the extended
    abstract until it is understood.

## The three paper conditions at 30 s (2026-12-01)

**The position condition is redefined.** The old position task (`uncertain_cylinder_push`) has a cart that can't
rotate, a pusher that barely grips it and a position-only goal, so it is not the same task as the other two. The
paper's position condition is now **the joint task with the CoM known** (`--task pos_pose`,
`scripts/baselines_pos_pose/`):
- the same scene, pose goal, starts, position prior, IMU yaw and random CoM offset per seed as the combined task
- every method's CoM belief pinned to the true CoM (`pin_com_to_truth`)
- the joint task's TUNED, not retuned

A seed is the same episode setup in the position and combined conditions: the oracle's seed 0 matches exactly. The
CoM condition shares the start pose and true CoM. The old position-task results above and in `baselines.md` are from
the earlier, position-only version.

**Runs, all 30 seeds and 30 s, six methods:**
- Position: `20261201-061659_pos_pose_stage3`
- CoM: `20261201-064620_com_stage3`
- Combined: the six from `20261130-024440_pos_com_stage3`

Paper figures from these runs are in `out/paper_figures_30s/`.

**Success at 30 s (by 15 s), with ours' paired wins/losses against each method at 30 s:**

| Method | Position | CoM | Combined |
|---|---|---|---|
| Oracle | 29 (28), 1/6 | 30 (29), 0/4 | 29 (28), 0/6 |
| Blind | 0 (0), 24/0 | 25 (23), 3/2 | 0 (0), 23/0 |
| CE-MPPI | 16 (16), **10/2, p 0.04** | 26 (26), 3/3 | 18 (15), 7/2, p 0.18 |
| MAP-MPPI | 17 (15), **8/1, p 0.04** | 28 (25), 1/3 | 16 (12), 9/2, p 0.07 |
| λ = 0 | 22 (21), 5/3, p 0.73 | 25 (23), 2/1 | 17 (15), **6/0, p 0.03** |
| **Ours** | **24 (21)** | **26 (25)** | **23 (18)** |

Hard starts (prior error > 0.5 m, 17 seeds), ours against CE, MAP and λ = 0: position 13 vs 7, 8 and 9; combined 11 vs
7, 8 and 7.

- **Position condition:** ours beats both point estimates (CE and MAP) significantly. Against λ = 0 the gap is small
  (5/3), so here the gain comes mostly from averaging over the belief, not from the information term. That is the
  reverse of the combined condition.
- **CoM condition:** nothing separates, as at 15 s. Ordinary pushes already reveal the CoM.
- **Combined condition:** the information term is what separates ours (6/0 against λ = 0). The point estimates are
  below ours, but not significantly.
- **Ours across conditions (same seeds):** position 24 vs combined 23 (5/4), and CoM 26 vs combined 23 (6/3). Adding
  the CoM uncertainty on top of position uncertainty costs ours almost nothing, which fits H3's rewording.
