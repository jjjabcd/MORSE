"""Weights & Biases integration for router training — kept in its own module (not
inlined in train_common.py) so every wandb-specific concern lives in one place: the
lazy/optional import, the resume-reconnect contract, and the dashboard's key layout.

`import wandb` below is the third-party package, not this module — Python 3's import
system resolves absolute imports first, so `morse.router.wandb` never shadows itself
here, even though the file and the package share a bare name.

`train_router()` never imports wandb directly; it only ever touches the `run` object
(or `None`) that `init_run()` returns here, the same way `log_fn=print` is injected —
so `morse.router.train_common` stays fully usable with wandb never installed, as long as
`--wandb` is never passed.
"""
from typing import Dict, Optional


def try_import():
    """Import wandb, or raise an actionable error — call only when --wandb is set."""
    try:
        import wandb
    except ImportError as e:
        raise ImportError(
            'wandb logging requested (--wandb) but the wandb package is not '
            'installed; install it with:  pip install ".[wandb]"') from e
    return wandb


def init_run(args, wandb_run_id: Optional[str]):
    """Start (fresh run) or reconnect to (--resume) a wandb run for this process.

    Returns None if --wandb wasn't passed, so callers can treat the return value as
    "wandb is on" without re-checking args.wandb everywhere.
    """
    if not args.wandb:
        return None
    wandb = try_import()
    from morse.router.utils import encoder_label

    # group/job_type mirror the local outputs/router/{task}/{llm}/{mode}/
    # nesting onto wandb's own grouping mechanism, so the project's run table/workspace
    # clusters by task (group) with none/beam (job_type) as the sub-variant within it —
    # every encoder of a task lands in the same group, so comparisons
    # comparisons stay in one view instead of needing a separate scheme to keep in sync.
    # The encoder isn't its own group/job_type dimension (there's no third slot without
    # losing the none/beam split that's the more common comparison) — it's still fully
    # visible in the run name and in the run's Config panel (`--encoder_model`).
    #
    # Tags are a separate, freeform filter/search axis (unlike group/job_type, a run can
    # carry several and they don't imply any workspace nesting) — one tag per dimension
    # a user might want to slice the whole project's run table by, beam_score included
    # only for train_beam.py (train_none.py's args has no such attribute).
    tags = [args.task, args.traj_strategy, encoder_label(args.encoder_model)]
    beam_score = getattr(args, "beam_score", None)
    if beam_score is not None:
        tags.append(f"beam_score:{beam_score}")

    init_kwargs = dict(
        project=args.wandb_project,
        name=(f"{args.task}-{encoder_label(args.encoder_model)}-"
              f"{args.traj_strategy}"),
        config=vars(args), group=args.task, job_type=args.traj_strategy, tags=tags)
    if args.wandb_entity:
        init_kwargs["entity"] = args.wandb_entity
    if args.resume and wandb_run_id:
        init_kwargs["id"] = wandb_run_id
        init_kwargs["resume"] = "must"
    elif args.resume:
        print("[router-train] resumed checkpoint has no wandb_run_id (predates "
             "--wandb support); starting a new wandb run", flush=True)

    run = wandb.init(**init_kwargs)
    print(f"[router-train] wandb run: {run.id} ({run.url or 'offline'})", flush=True)
    return run


def log_step(run, *, step: int, policy_loss: float, baseline_loss: float,
             entropy: float = 0.0,
             mean_reward: float, reward_std: float, mean_similarity: float,
             mean_improvement: float, train_success_rate: float, avg_timesteps: float,
             timesteps_std: float, stop_immediately_rate: float,
             episode_lengths: "list[int]", mean_objectives_improved: float,
             objectives_improved: "list[int]", n_traj: int, best_reward: float,
             objective_stats: Dict[str, Dict[str, float]]) -> None:
    """Log one step's metrics. No-op if `run` is None (wandb off).

    `step` is passed as wandb's own `step=` kwarg (see the bottom of this function) so
    the run's internal `_step` counter — labeled "Step" on every wandb chart's x-axis —
    is always exactly our step counter, including across `--resume` (relying on wandb's
    own auto-increment instead would desync the x-axis after a resume, since a fresh
    process restarts that counter from 0). No extra "step-labeling" metric or
    `define_metric` call is needed here: `step` *is* what wandb already calls "Step", so
    the native axis label is already correct — don't reintroduce a competing metric to
    "fix" a label that isn't wrong.

    Naming follows the convention RePO's own GRPO/RePO trainer uses for its wandb
    logging (`x_grpo_trainer.py`/`x_repo_trainer.py`, both HF `Trainer` subclasses):
    flat bare keys for the run-level aggregates (`loss`, `reward`, `reward_std`,
    `completion_length` there — `policy_loss`/`reward`/`reward_std`/`avg_timesteps` here),
    and `/`-grouping reserved specifically for the one enumerable per-item breakdown
    (their `rewards/{reward_func_name}`; our `success/{property}` and
    `improvement/{property}`) — not applied to everything, so it doesn't fragment the
    aggregates across a dozen tiny panels the way grouping every key would.

    `entropy`: mean per-timestep categorical entropy of the action distribution this
    step's batch was sampled from (closed-form, computed at rollout time — see
    `agent.rollout`'s docstring) — `0.0` for algorithms/steps that don't compute it
    (there's always a real value since v4, this default just guards old call sites).
    Rises means the policy is exploring more broadly; a sharp early drop toward 0 is
    the same "collapsing onto one action" signal `stop_immediately_rate` catches from
    a different angle.

    `baseline_loss` (not "value_loss"): the MSE between the value head's prediction and
    the actual return — it trains the REINFORCE baseline, so the metric is named for
    what it does. `min_similarity` isn't logged here: it's a constant for the whole run
    (already visible in the run's Config panel from `wandb.init(config=vars(args))`),
    not a per-step measurement, so repeating it every step would just be noise —
    if you want it as a reference line next to `similarity`, wandb's line-plot panel
    settings can add one from a Config value directly, no extra logged metric needed.

    `objective_stats`: {property: {"success_rate": float, "mean_delta": float}} — only
    for properties that were actually an objective in this step's batch (e.g. a
    bdp run never has a "qed" key), so the dashboard never shows a flat 0 line for an
    objective this run never touches.

    `timesteps_std`/`stop_immediately_rate`/`episode_lengths` exist alongside
    `avg_timesteps` because the mean alone can't tell "every episode got uniformly a
    bit shorter" apart from "most still run long but a growing share collapse to an
    immediate STOP" — the second is a training-health red flag (the policy giving up
    instead of learning), the first usually isn't. `stop_immediately_rate` is the
    direct measurement (fraction of episodes whose very first action was STOP);
    `episode_lengths` (this step's raw per-episode timestep counts) is logged as a
    `wandb.Histogram` so the *shape* of the distribution is visible per step, not just
    two summary scalars — these three are wandb-only (not mirrored to
    train_history.csv, unlike avg_timesteps: adding columns to that CSV's fixed schema
    would break `--resume` appending new-format rows after an old-format header, see
    `utils.load_history_csv`).

    `mean_objectives_improved`/`objectives_improved` are the count-based sibling of
    `train_success_rate` (all-or-nothing: every objective improved or it doesn't count)
    and `improvement` (the continuous 0-1 fraction improved) — logging "how many of
    this episode's objectives actually improved" as a plain integer count (0..however
    many objectives that task has) reads more directly than back-deriving it from a
    fraction. `objectives_improved` (this step's raw per-episode counts) gets the same
    `wandb.Histogram` treatment as `episode_lengths`, for the same reason: two scalars
    can't show whether a batch is "everyone got 1 of 3" vs "half get 0, half get 3".
    """
    if run is None:
        return

    payload = {
        "policy_loss": policy_loss,
        "baseline_loss": baseline_loss,
        "entropy": entropy,
        "reward": mean_reward,
        "reward_std": reward_std,
        "best_reward": best_reward,
        "similarity": mean_similarity,
        "improvement": mean_improvement,
        "success_rate": train_success_rate,
        "avg_timesteps": avg_timesteps,
        "timesteps_std": timesteps_std,
        "stop_immediately_rate": stop_immediately_rate,
        "objectives_improved": mean_objectives_improved,
        "n_traj": n_traj,
    }
    for prop, stats in objective_stats.items():
        payload[f"success/{prop}"] = stats["success_rate"]
        payload[f"improvement/{prop}"] = stats["mean_delta"]

    if episode_lengths or objectives_improved:
        import wandb
        if episode_lengths:
            payload["episode_length_hist"] = wandb.Histogram(episode_lengths)
        if objectives_improved:
            payload["objectives_improved_hist"] = wandb.Histogram(objectives_improved)

    run.log(payload, step=step)
