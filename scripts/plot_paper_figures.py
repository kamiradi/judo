# Copyright (c) 2025 Robotics and AI Institute LLC. All rights reserved.

"""Paper figures and table for the three uncertain push conditions, from stage 3 runs of ablate_uncertain_push.py.

Sized for one IEEE column (3.5 in), in plain matplotlib style. There are no titles, since the caption names each figure.

Usage (from the repo root), in the same throwaway env as plot_ablations.py:
    pixi exec -s python -s numpy -s matplotlib -s rich python scripts/plot_paper_figures.py \
        --position out/ablations/<dir> [<dir> ...] --com out/ablations/<dir> --pos-com out/ablations/<dir>

You can pass several run folders for one condition, for example a separate MAP run next to the ladder run. They are
merged by ablation name, and the later folder wins. Success means success within each run's own episode length; the
script prints that length per condition so it can go in the caption.

Writes, into --out (default out/paper_figures/):
    success_rates.pdf/.png             grouped bars: success rate per method and condition, 95% Wilson intervals
    belief_error_median_pos_com.*      combined condition: position (top) and CoM (bottom) belief error over time,
                                       median and interquartile range over seeds, with an inset enlarging the
                                       position belief's collapse
    belief_error_median_pos_com_position.*, belief_error_median_pos_com_com.*   the same panels alone (no inset)
    belief_error_pos_com*              the same three figures with mean +- SE over seeds, no inset
    localized_fraction_pos_com.*       combined condition: % of seeds whose belief error is below the run's gate
                                       thresholds over time: position error < localized_std (top), CoM error <
                                       com_info_gate_std (bottom). Each panel is also saved alone (_position, _com).
    success_table.tex                  booktabs tabular, cells "rate [lo, hi]" in %
    README.md                          what each output is computed from, with the runs, n and thresholds used
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from plot_ablations import load_run, wilson  # noqa: E402  (sibling script: scripts/ is on sys.path)

plt.rcdefaults()  # plot_ablations sets its own style on import; the paper figures use matplotlib's defaults
plt.rcParams.update(
    {
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "pdf.fonttype": 42,  # embed TrueType fonts (IEEE PDF checks reject Type 3)
        "ps.fonttype": 42,
    }
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS = REPO_ROOT / "out" / "ablations"
COLUMN_WIDTH = 3.5  # in, one IEEE column

# Methods in the paper, in display order: ablation name -> label. Rename here.
METHODS = {
    "oracle": "Oracle",
    "blind": "Blind",
    "certainty_equivalent": "CE-MPPI",
    "map": "MAP-MPPI",
    "no_info": "ActiveContact-MPPI ($\\lambda=0$)",
    "ours": "ActiveContact-MPPI",
}
# Okabe & Ito (2008) colourblind-safe palette, "Color Universal Design". Black and yellow are left out.
COLOURS = {
    "oracle": "#E69F00",  # orange
    "blind": "#CC79A7",  # reddish purple
    "certainty_equivalent": "#56B4E9",  # sky blue
    "map": "#009E73",  # bluish green
    "no_info": "#0072B2",  # blue
    "ours": "#D55E00",  # vermillion
}
LINESTYLES = {"certainty_equivalent": (0, (1, 1)), "map": (0, (4, 1.5)), "no_info": (0, (4, 1, 1, 1)), "ours": "-"}
BELIEF_METHODS = ["certainty_equivalent", "map", "no_info", "ours"]  # methods whose plans use the filtered belief

# Condition key -> (argument, group label, LaTeX column header, placeholder runs until the 30 s re-runs exist)
CONDITIONS = {
    "position": ("position", "Position", "Position", ["20261125-143306_stage3"]),
    "com": ("com", "CoM", "CoM", ["20261126-230247_com_stage3"]),
    "pos_com": ("pos_com", "Position + CoM", "Position + CoM", ["20261130-024440_pos_com_stage3"]),
}


def load_condition(run_dirs: list[Path]) -> tuple[dict[str, dict], dict[str, Path], float]:
    """Merge the runs of one condition by ablation name (later runs win). Returns configs, their run dir, duration."""
    configs, sources, durations = {}, {}, set()
    for run_dir in run_dirs:
        cs, _, run_config = load_run(run_dir)
        durations.add(run_config["duration"])
        for c in cs:
            configs[c["name"]], sources[c["name"]] = c, run_dir
    assert len(durations) == 1, f"Runs with different episode lengths {sorted(durations)} cannot be merged: {run_dirs}"
    return configs, sources, durations.pop()


def success_stats(c: dict) -> tuple[int, int, float, float, float]:
    """(k, n, rate, lo, hi) with the 95% Wilson interval."""
    k, n = int(c["success"].sum()), len(c["success"])
    lo, hi = wilson(k, n)
    return k, n, k / n, lo, hi


def plot_success_rates(data: dict[str, dict[str, dict]], out: Path) -> None:
    """Three groups (conditions) of one bar per method, with 95% Wilson intervals. A missing method leaves a gap."""
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 2.3))
    width = 0.8 / len(METHODS)
    for i, (name, label) in enumerate(METHODS.items()):
        xs, rates, errs = [], [], [[], []]
        for g, key in enumerate(CONDITIONS):
            if name not in data[key]:
                continue
            _, _, rate, lo, hi = success_stats(data[key][name])
            xs.append(g + (i - (len(METHODS) - 1) / 2) * width)
            rates.append(100 * rate)
            errs[0].append(100 * (rate - lo))
            errs[1].append(100 * (hi - rate))
        ax.bar(xs, rates, width, yerr=errs, color=COLOURS[name], label=label,
               error_kw={"elinewidth": 0.8, "capsize": 1.5, "capthick": 0.8})  # fmt: skip
    ax.set_xticks(range(len(CONDITIONS)), [CONDITIONS[k][1] for k in CONDITIONS])
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(0, 100)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    fig.tight_layout()
    save(fig, out / "success_rates")


def load_traces(run_dir: Path) -> dict:
    """belief_error.json, or the per-episode belief_error.jsonl of a run that stopped before its final write."""
    path = run_dir / "belief_error.json"
    if path.exists():
        return json.loads(path.read_text())
    data = {"plan_dt": json.loads((run_dir / "run_config.json").read_text())["plan_dt"], "traces": {}, "com_traces": {}}
    for line in (run_dir / "belief_error.jsonl").read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            data["traces"].setdefault(rec["ablation"], {})[str(rec["seed"])] = rec["trace"]
            data["com_traces"].setdefault(rec["ablation"], {})[str(rec["seed"])] = rec.get("com_trace", [])
    return data


def band_trace(traces: dict[str, list[float]], plan_dt: float, stat: str) -> tuple[np.ndarray, ...]:
    """Time, centre line and band over seeds, cut to the shortest trace.

    stat "mean": mean +- standard error. stat "median": median and interquartile range, which a few seeds with a lost
    cart (errors of metres) cannot drag around.
    """
    length = min(len(t) for t in traces.values())
    errs = np.array([t[:length] for t in traces.values()])
    t = plan_dt * np.arange(length)
    if stat == "median":
        q25, median, q75 = np.percentile(errs, [25, 50, 75], axis=0)
        return t, median, q25, q75
    mean = errs.mean(0)
    se = errs.std(0, ddof=1) / np.sqrt(len(errs)) if len(errs) > 1 else np.zeros(length)
    return t, mean, mean - se, mean + se


def episode_length(run_dir: Path) -> float:
    """Episode length (s) of a run."""
    return float(json.loads((run_dir / "run_config.json").read_text())["duration"])


def plot_belief_panel(
    ax: plt.Axes, field: str, configs: dict, sources: dict, traces: dict[Path, dict], stat: str
) -> None:
    """Belief error over time for each method that plans with the filtered belief (see band_trace for `stat`)."""
    for name in BELIEF_METHODS:
        if name not in configs:
            continue
        data = traces[sources[name]]
        per_seed = data.get(field, {}).get(name)
        if not per_seed:
            continue
        t, centre, lo, hi = band_trace(per_seed, data["plan_dt"], stat)
        ax.plot(t, centre, color=COLOURS[name], linestyle=LINESTYLES[name], linewidth=1.2, label=METHODS[name])
        ax.fill_between(t, lo, hi, color=COLOURS[name], alpha=0.2, linewidth=0)
    ax.set_ylim(bottom=0)
    ax.set_xlim(0, max(episode_length(sources[n]) for n in BELIEF_METHODS if n in configs))  # no gap at the end


LOST_ERROR = 0.5  # m (the position prior's sigma): a seed ending with a larger position error has lost the cart
BELIEF_PANELS = [("traces", "Position error (m)", "position"), ("com_traces", "CoM error (m)", "com")]
# The position belief collapses within a few seconds of first contact; the inset shows this window (s) enlarged.
COLLAPSE_WINDOW = (0.5, 3.5)
INSET_BOUNDS = [0.36, 0.53, 0.61, 0.44]  # inset position in the top panel's axes fraction: x, y, width, height


def plot_belief_error(
    configs: dict, sources: dict, out: Path, stat: str, stem: str, inset: bool, headroom: float = 1.0
) -> None:
    """Combined condition: position error (top) and CoM error (bottom), plus each panel on its own.

    With `inset`, the top panel of the two-panel figure carries an enlarged view of the position belief's collapse.
    `headroom` > 1 stretches the top panel's y range (and makes it taller) so the inset sits above the curves.
    """
    traces = {d: load_traces(d) for d in set(sources.values())}
    fig, axs = plt.subplots(
        2, 1, figsize=(COLUMN_WIDTH, 3.6 if headroom > 1 else 3.2), sharex=True,
        gridspec_kw={"height_ratios": [1.4, 1] if headroom > 1 else [1, 1]},
    )  # fmt: skip
    for ax, (field, ylabel, _) in zip(axs, BELIEF_PANELS, strict=True):
        plot_belief_panel(ax, field, configs, sources, traces, stat)
        ax.set_ylabel(ylabel)
    if inset:
        top = axs[0].get_ylim()[1]
        ins = axs[0].inset_axes(INSET_BOUNDS)
        plot_belief_panel(ins, "traces", configs, sources, traces, stat)
        ins.set_xlim(*COLLAPSE_WINDOW)
        ins.set_ylim(0, top)
        ins.set_xticks(np.arange(np.ceil(COLLAPSE_WINDOW[0]), COLLAPSE_WINDOW[1] + 1e-9))
        ins.tick_params(labelsize=6)
        axs[0].set_ylim(0, headroom * top)
        axs[0].set_yticks([y for y in axs[0].get_yticks() if y <= top])  # no ticks in the headroom
        axs[0].indicate_inset_zoom(ins, edgecolor="0.4")
    axs[-1].set_xlabel("Time (s)")
    axs[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    fig.tight_layout()
    save(fig, out / stem)

    for field, ylabel, suffix in BELIEF_PANELS:
        fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 1.9))
        plot_belief_panel(ax, field, configs, sources, traces, stat)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False, ncol=1)
        fig.tight_layout()
        save(fig, out / f"{stem}_{suffix}")


def plot_belief_error_side(configs: dict, sources: dict, out: Path, stat: str, stem: str) -> None:
    """Combined condition: position error (left) and CoM error (right) side by side, one column wide."""
    traces = {d: load_traces(d) for d in set(sources.values())}
    fig, axs = plt.subplots(1, 2, figsize=(COLUMN_WIDTH, 1.75))
    for ax, (field, ylabel, _) in zip(axs, BELIEF_PANELS, strict=True):
        plot_belief_panel(ax, field, configs, sources, traces, stat)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel(ylabel)
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    fig.tight_layout()
    save(fig, out / stem)


# Fraction panels: trace field, threshold (a task config field, read from each run), y label, file suffix.
FRACTION_PANELS = [
    ("traces", "task.localized_std", "Seeds localised (%)", "position"),
    ("com_traces", "task.com_info_gate_std", "CoM identified (%)", "com"),
]


def method_setting(run_dir: Path, name: str, key: str) -> float:
    """A config value as `name` ran it in `run_dir`: its own override if any, else the run's baseline value."""
    run_config = json.loads((run_dir / "run_config.json").read_text())
    return float(run_config["ablations"][name].get(key, run_config["baseline"][key]))


def plot_fraction_panel(
    ax: plt.Axes, field: str, threshold_key: str, configs: dict, sources: dict, traces: dict[Path, dict]
) -> None:
    """Percentage of seeds whose belief error is below the threshold at each time (not latched: a seed can drop out)."""
    for name in BELIEF_METHODS:
        if name not in configs:
            continue
        data = traces[sources[name]]
        per_seed = data.get(field, {}).get(name)
        if not per_seed:
            continue
        threshold = method_setting(sources[name], name, threshold_key)
        length = min(len(t) for t in per_seed.values())
        errs = np.array([t[:length] for t in per_seed.values()])
        t = data["plan_dt"] * np.arange(length)
        ax.plot(t, 100 * (errs < threshold).mean(0), color=COLOURS[name], linestyle=LINESTYLES[name], linewidth=1.2,
                label=METHODS[name])  # fmt: skip
    ax.set_ylim(0, 100)
    ax.set_xlim(0, max(episode_length(sources[n]) for n in BELIEF_METHODS if n in configs))  # no gap at the end


def plot_localized_fraction(configs: dict, sources: dict, out: Path) -> None:
    """Combined condition: % of seeds localised (top) and with the CoM identified (bottom), plus each panel alone."""
    traces = {d: load_traces(d) for d in set(sources.values())}
    fig, axs = plt.subplots(2, 1, figsize=(COLUMN_WIDTH, 3.2), sharex=True)
    for ax, (field, threshold_key, ylabel, _) in zip(axs, FRACTION_PANELS, strict=True):
        plot_fraction_panel(ax, field, threshold_key, configs, sources, traces)
        ax.set_ylabel(ylabel)
    axs[-1].set_xlabel("Time (s)")
    axs[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    fig.tight_layout()
    save(fig, out / "localized_fraction_pos_com")

    for field, threshold_key, ylabel, suffix in FRACTION_PANELS:
        fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 1.9))
        plot_fraction_panel(ax, field, threshold_key, configs, sources, traces)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False, ncol=1)
        fig.tight_layout()
        save(fig, out / f"localized_fraction_pos_com_{suffix}")


def save(fig: plt.Figure, stem: Path) -> None:
    """PDF for LaTeX (vector), PNG for a quick look."""
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def cell(c: dict | None) -> str:
    """Success rate with its 95% Wilson interval, in %, e.g. "77 [59, 88]"; "--" for a method that was not run."""
    if c is None:
        return "--"
    _, _, rate, lo, hi = success_stats(c)
    return f"{100 * rate:.0f} [{100 * lo:.0f}, {100 * hi:.0f}]"


def write_table(data: dict[str, dict[str, dict]], out: Path) -> None:
    """LaTeX booktabs tabular (methods x conditions) and the same table as markdown on stdout."""
    headers = [CONDITIONS[k][2] for k in CONDITIONS]
    rows = [(label, [cell(data[k].get(name)) for k in CONDITIONS]) for name, label in METHODS.items()]
    tex = [
        "\\begin{tabular}{l" + "c" * len(headers) + "}",
        "\\toprule",
        "Method & " + " & ".join(headers) + " \\\\",
        "\\midrule",
        *[f"{label} & " + " & ".join(cells) + " \\\\" for label, cells in rows],
        "\\bottomrule",
        "\\end{tabular}",
    ]
    (out / "success_table.tex").write_text("\n".join(tex) + "\n")
    print("| Method | " + " | ".join(headers) + " |")
    print("|---" * (len(headers) + 1) + "|")
    for label, cells in rows:
        plain = label.replace("$\\lambda=0$", "λ=0")
        print(f"| {plain} | " + " | ".join(cells) + " |")


# What each method is (for the README). The oracle and blind bounds differ slightly per condition; see each run's
# scripts/baselines*/<method>.py DESCRIPTION for the exact wording.
METHOD_NOTES = {
    "oracle": "plans with the true latent quantities (cart position and/or CoM): an upper bound",
    "blind": "the full method with its belief frozen at the prior (observations never update it): a lower bound",
    "certainty_equivalent": "same filter; plans with the belief mean only, as if it were the truth",
    "map": "same filter; plans with the belief mode only (peak of a weighted Gaussian kernel density over the "
    "particles, Scott's-rule bandwidth); in the combined condition the position and CoM modes are taken separately",
    "no_info": "same filter; averages the task reward over sampled guesses from the belief, information term(s) off",
    "ours": "same filter; averages the task reward over sampled guesses and adds the information-gain term(s); in "
    "the combined condition the CoM term (and CoM update) is gated until the position belief is localised",
}
# What is observed and latent, per runner task key (run_config["task_key"]) of the condition's runs.
TASK_NOTES = {
    "position": "legacy position task (non-rotating cart): touch only (contact flag and contact point); latent: cart "
    "x-y position",
    "pos_pose": "touch plus the cart's yaw and yaw rate (an IMU); latent: cart x-y position; the CoM offset (random "
    "per seed, as in the other conditions) is known",
    "com": "cart pose observed; latent: CoM offset from the geometric centre",
    "pos_com": "touch plus the cart's yaw and yaw rate (an IMU); latent: cart x-y position and CoM offset",
}


def run_task_key(sources: dict[str, Path]) -> str:
    """The runner task key shared by a condition's runs ('position', 'pos_pose', 'com' or 'pos_com')."""
    keys = {json.loads((d / "run_config.json").read_text()).get("task_key", "position") for d in set(sources.values())}
    assert len(keys) == 1, f"A condition's runs come from different tasks: {sorted(keys)}"
    return keys.pop()


def rollout_budget(run_dir: Path, name: str) -> str:
    """'K x M' control sequences x belief guesses as `name` ran it."""
    k = method_setting(run_dir, name, "optimizer.num_rollouts")
    m = method_setting(run_dir, name, "task.num_plan_particles")
    return f"{k:.0f} x {m:.0f}"


def goal_text(sources: dict[str, Path]) -> str:
    """The success criterion of the task the runs used (only the legacy position task has a position-only goal)."""
    if run_task_key(sources) == "position":
        return "cart within 0.3 m of the goal position (position only, no yaw requirement)"
    return "cart within 0.3 m of the goal position and within yaw_tol (0.1 rad by default) of the goal yaw, at once"


def write_readme(data: dict, sources: dict, durations: dict, out: Path) -> None:
    """README.md next to the figures: what each output is computed from, for writing captions."""
    pc_data, pc_src = data["pos_com"], sources["pos_com"]
    belief = [n for n in BELIEF_METHODS if n in pc_data]
    run_cfg = {d: json.loads((d / "run_config.json").read_text()) for k in CONDITIONS for d in set(sources[k].values())}
    lines = [
        "# Paper figures: what each one is built from",
        "",
        "Generated by `scripts/plot_paper_figures.py`. Rerun it to regenerate the figures and this file. The",
        "run-specific values (folders, seeds, episode lengths, rollout budgets, thresholds, lost-seed counts) are",
        "read from the run folders.",
        "",
        "## Data",
        "",
        "The task: a 2-DoF position-controlled cylinder pusher, simulated in MuJoCo, pushes a cylindrical cart to a goal.",
        "The planner is MPPI, re-planning every 0.04 s. Each method is run on the same seeds; a seed fixes the start",
        "poses, the prior and the true CoM.",
        "",
        "| Condition | What is observed / latent | Run folder(s) | Episode length | Seeds | Methods missing |",
        "|---|---|---|---|---|---|",
    ]
    for key, (_, label, _, _) in CONDITIONS.items():
        dirs = sorted({d.name for d in sources[key].values()})
        seeds = sorted({s for d in set(sources[key].values()) for s in run_cfg[d]["seeds"]})
        missing = ", ".join(METHODS[n] for n in METHODS if n not in data[key]) or "none"
        lines.append(
            f"| {label} | {TASK_NOTES[run_task_key(sources[key])]} | {', '.join(f'`out/ablations/{d}`' for d in dirs)} | "
            f"{durations[key]:.0f} s | {seeds[0]}-{seeds[-1]} (n = {len(seeds)}) | {missing} |"
        )
    if len(set(durations.values())) > 1:
        lines += ["", "**The conditions use different episode lengths**, so their success rates are not directly "
                  "comparable. Say so in the caption, or re-run at one length."]  # fmt: skip
    lines += [
        "",
        "**Success:** the cart reaches the goal at any point within the episode. Goal per condition:",
        *[f"- {CONDITIONS[k][1]}: {goal_text(sources[k])}" for k in CONDITIONS],
        "",
        "The episode does not stop at success, so the belief traces run for the full episode length.",
        "",
        "## Methods",
        "",
        "Rollouts per planning step are matched (about 480): belief-averaged methods split them into K control",
        "sequences x M belief guesses, single-estimate methods use K = 480, M = 1.",
        "",
        "| Label | Ablation name | What it does | K x M (Position + CoM run) |",
        "|---|---|---|---|",
    ]
    for name, label in METHODS.items():
        budget = rollout_budget(pc_src[name], name) if name in pc_data else "--"
        lines.append(f"| {label} | `{name}` | {METHOD_NOTES[name]} | {budget} |")
    loc_key, com_key = FRACTION_PANELS[0][1], FRACTION_PANELS[1][1]
    loc = sorted({method_setting(pc_src[n], n, loc_key) for n in belief})
    com = sorted({method_setting(pc_src[n], n, com_key) for n in belief})
    lost = {METHODS[n]: int(np.sum(pc_data[n]["final_belief_err"] > LOST_ERROR)) for n in belief}
    lines += [
        "",
        "Posterior sampling (plan with one guess drawn from the belief) was run but is left out on purpose.",
        "",
        "## Outputs",
        "",
        "All figures are 3.5 in wide (one IEEE column), in plain matplotlib style with no titles. Each comes as a PDF",
        "(vector, fonts embedded) and a 300 dpi PNG.",
        "",
        "### `success_rates.pdf/.png` and `success_table.tex`",
        "",
        "- **Success rate:** the fraction of seeds that succeed, per method and condition. Groups on the x axis are",
        "  conditions; bars within a group are methods.",
        "- **Error bars and table brackets:** 95% Wilson score intervals, which are asymmetric. The table gives",
        "  `rate [lower, upper]` in %; `--` marks a method that has not been run for that condition.",
        "- A bar of height 0 (for example blind under position uncertainty) shows only its error bar.",
        "",
        "### `belief_error_pos_com.pdf/.png` (mean +- SE), Position + CoM condition only",
        "",
        "- **Top:** position error, |belief mean - true cart x-y position| (m), at every planning step (0.04 s).",
        "- **Bottom:** CoM error, |CoM belief mean - true CoM offset| (m), at every planning step.",
        f"- **Line and band:** mean +- standard error over the {len(pc_data['ours']['success'])} seeds.",
        f"- **Methods:** {', '.join(METHODS[n] for n in belief)}. Oracle and blind are left out because their plans",
        "  do not use the filtered belief.",
        "- **Caveat for the caption:** the mean is dominated by the few seeds whose belief diverges (the cart is",
        f"  lost). Seeds ending with position error above {LOST_ERROR} m: "
        + ", ".join(f"{k} {v}" for k, v in lost.items())
        + ". The steps in the curves are individual lost seeds moving.",
        "- `belief_error_pos_com_position.*` and `belief_error_pos_com_com.*` are the same panels on their own.",
        "- `belief_error_pos_com_side.*` is the same figure with the two panels side by side (position left, CoM",
        "  right), still one column wide.",
        "",
        "### `belief_error_median_pos_com.pdf/.png` (median and IQR), Position + CoM condition only",
        "",
        "- Same panels, methods and data as above. **Line:** median over seeds. **Band:** interquartile range (25th to",
        "  75th percentile).",
        f"- **Inset (top panel):** the same position curves enlarged over {COLLAPSE_WINDOW[0]}-{COLLAPSE_WINDOW[1]} s,",
        "  where the position belief collapses after first contact. The grey box and lines mark the enlarged window.",
        "- Shows the typical seed, which the lost seeds cannot drag around.",
        "- `belief_error_median_pos_com_position.*` and `..._com.*` are the panels on their own (no inset).",
        "",
        "### `localized_fraction_pos_com.pdf/.png`, Position + CoM condition only",
        "",
        f"- **Top:** % of seeds whose position error is below {', '.join(f'{v:g}' for v in loc)} m "
        f"(`{loc_key.split('.')[1]}`), at each time.",
        f"- **Bottom:** % of seeds whose CoM error is below {', '.join(f'{v:g}' for v in com)} m "
        f"(`{com_key.split('.')[1]}`), at each time.",
        "- **Threshold caveat:** in the method these two values are thresholds on the belief's spread (standard",
        "  deviation): the gate that turns on CoM updates, and the point at which the CoM information term turns off.",
        "  Here they are applied to the belief error instead. Same values, different quantity.",
        "- **Not latched:** a seed that loses the cart again drops out of the count, which is why curves can dip.",
        "- No uncertainty band: with 30 seeds each percentage is uncertain by roughly +-10-15 points.",
        "- `localized_fraction_pos_com_position.*` and `..._com.*` are the panels on their own.",
        "",
    ]
    (out / "README.md").write_text("\n".join(lines))


def main() -> None:
    """Load the runs of each condition, then write the figures and the table."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for key, (arg, label, _, default) in CONDITIONS.items():
        parser.add_argument(f"--{arg.replace('_', '-')}", dest=key, nargs="+", type=Path,
                            default=[RUNS / d for d in default], help=f"stage 3 run folder(s), {label} condition")  # fmt: skip
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "out" / "paper_figures", help="output folder")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    data, sources, durations = {}, {}, {}
    for key in CONDITIONS:
        data[key], sources[key], durations[key] = load_condition(getattr(args, key))
        ns = sorted({len(c["success"]) for name, c in data[key].items() if name in METHODS})
        missing = [name for name in METHODS if name not in data[key]]
        print(f"{CONDITIONS[key][1]:15s} {durations[key]:.0f} s episodes, n = {ns}, missing: {missing or 'none'}")
    if len(set(durations.values())) > 1:
        print(f"WARNING: conditions use different episode lengths {durations}")

    write_table(data, args.out)
    plot_success_rates(data, args.out)
    plot_belief_error(data["pos_com"], sources["pos_com"], args.out, "mean", "belief_error_pos_com", inset=False)
    plot_belief_error_side(data["pos_com"], sources["pos_com"], args.out, "mean", "belief_error_pos_com_side")
    plot_belief_error(
        data["pos_com"], sources["pos_com"], args.out, "median", "belief_error_median_pos_com", inset=True
    )
    plot_localized_fraction(data["pos_com"], sources["pos_com"], args.out)
    write_readme(data, sources, durations, args.out)
    for _, threshold_key, ylabel, _ in FRACTION_PANELS:
        values = {
            method_setting(sources["pos_com"][n], n, threshold_key) for n in BELIEF_METHODS if n in data["pos_com"]
        }
        print(f"{ylabel}: belief error below {threshold_key.split('.')[1]} = {sorted(values)} m")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
