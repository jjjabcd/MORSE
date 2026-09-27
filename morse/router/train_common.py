"""
Shared router training loop: PPO (clipped surrogate) with a learned value baseline.

The reward exists only at the end of an episode (the multi-objective score of the final
molecule), so each timestep's return is that terminal reward discounted back over the
remaining timesteps. `algo_ppo.py` turns those returns into a clipped-surrogate update,
and the value head supplies the baseline that keeps the gradient variance down.

Qwen never receives gradients; the optimizer only sees `RouterPolicy`'s parameters.

This module has no strategy awareness (`none` vs `beam`) and no `main()` — it's called
by `morse.router.train_none`/`morse.router.train_beam`, which each supply a
`collect_trajectories_fn(batch, score_properties) -> flat` closure over their own
rollout logic. See those modules to actually run training.

Terminology: a `step` here is one gradient update over one sampled batch of episodes
(`batch_episodes` of them) — not to be confused with a `timestep`, one edit action
inside a single episode (see `morse.router.agent`/`morse.router.beam`).
"""
import os
import random
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from tqdm import tqdm

from morse.router import algo_ppo as algo
from morse.router.agent import STOP_ACTION
from morse.router.state import PROPERTY_ORDER
from morse.router import wandb as router_wandb

# Per-objective columns only ever populate for the properties a given run's task
# actually optimizes (e.g. bdp never touches qed) — see _objective_stats().
HISTORY_HEADER = (
    ["step", "policy_loss", "baseline_loss", "mean_reward", "mean_similarity",
     "mean_improvement", "train_success_rate"]
    + [f"{stat}_{prop}" for prop in PROPERTY_ORDER for stat in ("improved_rate", "mean_delta")]
    + ["avg_timesteps", "n_traj", "elapsed_min"]
)


def _objective_stats(flat) -> Dict[str, Dict[str, float]]:
    """Aggregate `flat`'s per-episode `obj_stats` (last element of each tuple) into
    {property: {"success_rate": ..., "mean_delta": ...}} for this step — only for
    properties that were actually an objective of at least one episode in `flat` (a
    single-task run only ever has 3 of the 4; a mixed "all" batch could have all 4)."""
    by_prop: Dict[str, List[Dict[str, float]]] = {}
    for f in flat:
        for prop, s in f[-1].items():
            by_prop.setdefault(prop, []).append(s)
    return {
        prop: {
            "success_rate": float(np.mean([s["improved"] for s in stats])),
            "mean_delta": float(np.mean([s["delta"] for s in stats])),
        }
        for prop, stats in by_prop.items()
    }


def train_router(policy, dataset, *, out_dir: str,
                 collect_trajectories_fn, strategy_label: str, action_names: List[str],
                 algo_kwargs: dict = None,
                 total_episodes: int = 5000, batch_episodes: int = 16,
                 gamma: float = 0.95, lr: float = 3e-4,
                 grad_clip: float = 1.0, value_coef: float = 0.5,
                 entropy_coef: float = 0.0, entropy_coef_final: Optional[float] = None,
                 reward_fn=None, min_similarity_final: Optional[float] = None,
                 display_every: int = 50, ckpt_every: int = 500,
                 seed: int = 0, log_fn=print,
                 start_step: int = 0, optimizer_state=None, rng_state=None,
                 torch_rng_state=None, sampler_state=None, best_reward_init: float = -1.0,
                 reward_ema_init=None, algo_state_init=None,
                 save_trajectories: bool = False,
                 save_trajectories_every: int = 1, wandb_run=None):
    """PPO (`algo_ppo.py`) + baseline over router episodes. Returns the
    full history rows (including any prior session's, when resuming).

    `collect_trajectories_fn(batch, score_properties=..., need_cache=...)` is the sole
    hook into strategy-specific rollout logic — it must return
    `([(timesteps, reward, sim, improvement, source_smiles, objectives, dense_rewards,
    obj_stats), ...], emb_cache)` regardless of whether one trajectory or several came
    back per episode (`train_none.py`/`train_beam.py` each build this as a
    `functools.partial` closing over `policy, encoder, editors, reward_fn` and their own
    static config). `timesteps` tuples have the shape `(logprob, value, action_name,
    smiles_before, smiles_after, properties, entropy)`, identical from both rollout
    strategies. `dense_rewards` is the per-timestep potential-based reward stream
    (`sum(dense_rewards) == reward` exactly — see `agent.rollout`'s docstring); `reward`
    itself stays the episode's terminal Φ for this function's own logging/`best.pt`
    selection below, unaffected by dense rewards. `emb_cache` is `None` unless
    `need_cache=True`, which this function always passes (PPO's `update` re-runs
    `RouterPolicy`'s cheap heads across `ppo_epochs` from this cache instead of
    re-paying the frozen encoder's forward pass — see `agent.rollout`'s docstring for
    what it holds). `strategy_label` is used only cosmetically, in the tqdm
    description. `action_names` is this run's task-specific action space (see
    `agent.task_action_names`) — saved into every checkpoint (`_resume_checkpoint`,
    `best.pt`) so `--resume`/`load_policy` can hard-error on a task mismatch instead of
    silently loading a policy whose action indices mean something different (see
    `model.load_policy`'s docstring).

    `algo_kwargs` carries whatever `algo_ppo.py`'s `build_batch`/`update` need
    (`ppo_epochs`/`clip_eps`/`ppo_buffer_size`) straight through to both calls — it
    ignores any other keys (see its `**_algo_kwargs`). `algo_state_init`/the returned
    per-step `algo_state` is opaque to this function: it's `algo_ppo.py`'s FIFO replay
    buffer, threaded through `_resume_checkpoint` so `--resume` doesn't silently drop
    it and restart the buffer empty.

    Each step draws `batch_episodes` records from a shuffle-without-replacement
    `morse.router.utils.EpochSampler` — a real "epoch" over the dataset, reshuffled and
    restarted whenever a chunk can't be filled from what's left of the current one. Resuming
    needs to continue the exact same shuffle position, not start a fresh epoch, so
    `sampler_state` (the sampler's shuffled order + position) is restored alongside
    `rng_state`/`torch_rng_state` — all three describe the sequence a run would have
    produced had it never stopped, not just its statistics.

    Two independent RNGs need restoring, not one: `rng` (Python's `random`, which also
    drives the `EpochSampler`'s reshuffles) picks which dataset records go into each
    batch, while `torch`'s own global RNG drives both the trunk's dropout masks and the
    policy's `Categorical(...).sample()` action draws. Reseeding only the former (or
    reseeding torch at all when resuming) leaves the torch-driven half of the run
    desynchronized from where it left off.

    `wandb_run` is an already-`wandb.init()`-ed run object (or None), not a bool — the
    caller owns the import/init/resume-id logic (each entry point's main() below) so
    this module never imports wandb itself and stays usable without it installed.

    `entropy_coef_final` (default `None` = no decay, `entropy_coef` stays constant the
    whole run, exactly the pre-existing behavior) linearly anneals the entropy bonus
    from `entropy_coef` at step 1 down to `entropy_coef_final` at `step == total_steps`
    (`entropy_coef` itself is the *start* value whenever decay is on). Motivation: a
    flat entropy bonus can keep fighting the reward gradient for the entire run instead
    of just the early exploration phase, which is one plausible explanation for a
    policy whose action-distribution entropy sits at ~max(=ln(n_actions)) even at the
    final step (observed on the `add_fp` fp_v1 sweep, entropy ratio ~0.999-1.000 of
    max at step 468/468) — greedy eval then deterministically picks whatever tiny,
    possibly systematic bias sits on top of otherwise near-uniform logits, which reads
    as total action collapse even though nothing was ever confidently learned. Purely a
    function of `step`/`total_steps` (both already correctly restored on `--resume`),
    so it needs no extra checkpoint state to resume correctly.

    `min_similarity_final` (default `None` = no schedule, `reward_fn.min_similarity`
    stays whatever it was constructed with) linearly moves `reward_fn.min_similarity`
    from its value at call time (the *start*) to `min_similarity_final` (the *end*,
    at `step == total_steps`) — same linear schedule as `entropy_coef_final`, just
    applied to the reward gate instead of the loss, and typically ramping the gate
    *up* rather than down. `reward_fn` must be passed whenever this is set (raises
    otherwise). Motivation: fp_v1/fp_v1.1 raw-property comparison found ~28-37% of
    late-training episodes actually improved every objective, far above the <0.3%
    that scored any reward at all — with mean final similarity sitting right at the
    min_similarity=0.4 gate, consistent with a policy that hasn't learned to `stop`
    early enough yet to have much hope of clearing it. Starting the gate loose lets
    those early, real improvements actually pay out and teach the policy something,
    before the gate tightens back to the real target it has to satisfy by the end of
    training. Purely a function of `step`/`total_steps` like `entropy_coef_final`, but
    mutates `reward_fn` in place rather than a local variable — a `--resume`'d run
    reconstructs `reward_fn` fresh regardless (it was never part of a checkpoint), so
    the schedule still resumes at the right point automatically.
    """
    if min_similarity_final is not None and reward_fn is None:
        raise ValueError("min_similarity_final requires reward_fn (the schedule mutates "
                         "reward_fn.min_similarity in place each step)")
    min_similarity_start = reward_fn.min_similarity if reward_fn is not None else None

    algo_kwargs = algo_kwargs or {}
    algo_state = algo_state_init
    rng = random.Random(seed)
    if rng_state is not None:
        rng.setstate(rng_state)

    if torch_rng_state is not None:
        # RNG state blobs are always plain CPU ByteTensors by PyTorch convention, even
        # the ones describing a CUDA generator's state — but main()'s
        # `torch.load(..., map_location=dev)` remaps *every* tensor in the checkpoint
        # onto `dev`, this pair included. torch.set_rng_state() then rejects a
        # CUDA-resident tensor ("RNG state must be a torch.ByteTensor"), so force both
        # back onto CPU here regardless of what map_location did to them.
        torch.set_rng_state(torch_rng_state["cpu"].cpu())
        if torch.cuda.is_available() and torch_rng_state.get("cuda") is not None:
            # get_rng_state_all() saves one entry per CUDA device *visible on the
            # training machine* -- resuming on a machine with fewer visible GPUs (e.g.
            # a 4-GPU box's checkpoint resumed on a 2-GPU box) would otherwise index
            # past torch.cuda.device_count() and crash. Only restore what this machine
            # actually has; the run only ever uses one GPU (--*_device) anyway, so the
            # dropped entries were never going to be read back.
            cuda_states = torch_rng_state["cuda"][:torch.cuda.device_count()]
            torch.cuda.set_rng_state_all([s.cpu() for s in cuda_states])
    else:
        torch.manual_seed(seed)   # fresh run (or a checkpoint saved before resume support)

    from morse.router.utils import EpochSampler
    sampler = EpochSampler(dataset, rng)
    if sampler_state is not None:
        sampler.restore(sampler_state)

    opt = torch.optim.AdamW(policy.parameters(), lr=lr)
    if optimizer_state is not None:
        opt.load_state_dict(optimizer_state)

    from morse.router.utils import load_history_csv
    history: List[Tuple] = load_history_csv(os.path.join(out_dir, "train_history.csv")) \
        if start_step > 0 else []
    best_reward = best_reward_init if best_reward_init is not None else -1.0
    reward_ema = reward_ema_init
    total_steps = max(total_episodes // batch_episodes, 1)
    start = time.time()

    traj_dir = os.path.join(out_dir, "trajectories")
    if save_trajectories:
        os.makedirs(traj_dir, exist_ok=True)

    # tqdm gives continuous feedback (elapsed/ETA/live postfix) between the periodic
    # detailed log_fn lines below, which can otherwise be minutes apart on real GPU runs.
    # Route text through tqdm.write() when log_fn is the default print, so plain print()
    # calls don't tear the live bar; custom log_fn (e.g. tests) is left untouched.
    use_bar = log_fn is print
    def _log(msg: str) -> None:
        if use_bar:
            tqdm.write(msg)
        else:
            log_fn(msg, flush=True)

    if start_step >= total_steps:
        _log(f"[router] resumed at step {start_step} but --total_episodes only "
             f"reaches step {total_steps}; nothing to do. Raise --total_episodes to "
             f"train further (it is the absolute target, not an additional amount).")

    pbar = tqdm(range(start_step + 1, total_steps + 1), initial=start_step, total=total_steps,
               desc=f"[router:{strategy_label}]", unit="it", dynamic_ncols=True,
               disable=not use_bar)
    for step in pbar:
        # Linear min_similarity schedule (see this function's docstring) -- a no-op
        # whenever min_similarity_final is None, so this is exactly the old behavior
        # by default. Must happen before collect_trajectories_fn below, since that's
        # what actually reads reward_fn.min_similarity this step.
        if min_similarity_final is not None:
            frac = (step - 1) / max(total_steps - 1, 1)
            reward_fn.min_similarity = (min_similarity_start
                                        + frac * (min_similarity_final - min_similarity_start))

        will_save_traj = save_trajectories and step % save_trajectories_every == 0
        batch = algo.build_batch(sampler, batch_episodes, **algo_kwargs)
        flat, emb_cache = collect_trajectories_fn(batch, score_properties=will_save_traj,
                                                  need_cache=True)
        # Drop any zero-length trajectory, keeping emb_cache (when present) aligned
        # 1:1 with flat -- both were built from the same batch in the same order.
        if emb_cache is not None:
            kept = [(f, e) for f, e in zip(flat, emb_cache) if f[0]]
            flat = [f for f, _ in kept]
            emb_cache = [e for _, e in kept]
        else:
            flat = [f for f in flat if f[0]]
        if not flat:
            _log(f"[router {step:05d}] no trajectories collected; skipping")
            continue

        if will_save_traj:
            from morse.router.utils import save_trajectories_jsonl
            save_trajectories_jsonl(os.path.join(traj_dir, f"step_{step:05d}.jsonl"), step, flat)

        # Linear entropy_coef decay (see this function's docstring) -- a no-op
        # (current_entropy_coef == entropy_coef every step) whenever
        # entropy_coef_final is None, so this is exactly the old behavior by default.
        if entropy_coef_final is None:
            current_entropy_coef = entropy_coef
        else:
            frac = (step - 1) / max(total_steps - 1, 1)
            current_entropy_coef = entropy_coef + frac * (entropy_coef_final - entropy_coef)

        # algo.update() (algo_ppo.py) owns the entire loss computation and optimizer
        # step -- see its module docstring for the clipped-surrogate math.
        loss_info, algo_state = algo.update(
            policy, opt, flat, gamma=gamma, value_coef=value_coef, grad_clip=grad_clip,
            entropy_coef=current_entropy_coef, algo_state=algo_state, emb_cache=emb_cache,
            **algo_kwargs)

        rewards = [f[1] for f in flat]
        sims = [f[2] for f in flat]
        imps = [f[3] for f in flat]
        mean_reward = float(np.mean(rewards))
        reward_std = float(np.std(rewards))
        # Episode-length spread, not just its mean -- a falling avg_timesteps alone
        # can't distinguish "every episode is uniformly running a bit shorter" from
        # "most still run long but a growing share collapse to an immediate STOP",
        # which is the failure mode worth catching early.
        # stop_immediately_rate reads the *first* action taken, not episode length,
        # since length==1 would also be true of a real (non-stop) edit under a
        # --max_timesteps of 1 -- an edge case this check doesn't need to special-case.
        timesteps_list = [len(f[0]) for f in flat]
        avg_timesteps = float(np.mean(timesteps_list))
        timesteps_std = float(np.std(timesteps_list))
        stop_immediately_rate = float(np.mean(
            [1.0 if f[0][0][2] == STOP_ACTION else 0.0 for f in flat]))
        elapsed = (time.time() - start) / 60.0

        # "Success" (every objective improved) is the coarser, all-or-nothing sibling of
        # `improvement`'s continuous fraction — both come for free from the same reward_fn
        # call, no extra oracle lookups. This is a *training-time* proxy only: it's read
        # off on-policy/beam-pruned rollouts over the train split, not the greedy
        # held-out rollouts evaluate.py scores, so don't compare it to that number.
        train_success_rate = float(np.mean([1.0 if im >= 1.0 - 1e-9 else 0.0 for im in imps]))

        # How many objectives improved per episode, as a count rather than
        # train_success_rate's all-or-nothing gate or `improvement`'s fraction --
        # reads each episode's own obj_stats (f[-1], per-episode, not the batch-level
        # aggregate _objective_stats() below computes), so it's exact regardless of how
        # many objectives that episode's task has (bdp/bdq/bpq: 3; --task all: 4).
        objectives_improved_list = [sum(1 for v in f[-1].values() if v["improved"])
                                    for f in flat]
        mean_objectives_improved = float(np.mean(objectives_improved_list))

        # Per-objective breakdown (success rate + mean delta), only for the properties
        # this step's batch actually optimized — see _objective_stats' docstring.
        obj_stats = _objective_stats(flat)
        obj_row = [obj_stats[prop][stat] if prop in obj_stats else None
                  for prop in PROPERTY_ORDER for stat in ("success_rate", "mean_delta")]

        history.append((step, loss_info["policy_loss"], loss_info["baseline_loss"],
                        mean_reward, float(np.mean(sims)), float(np.mean(imps)),
                        train_success_rate, *obj_row, avg_timesteps, len(flat),
                        round(elapsed, 2)))

        # Smoothed reward decides "best" — a single lucky batch should not win.
        reward_ema = mean_reward if reward_ema is None else 0.9 * reward_ema + 0.1 * mean_reward
        if reward_ema > best_reward:
            best_reward = reward_ema
            torch.save({"policy_state_dict": policy.state_dict(),
                       "action_names": action_names,
                       "policy_arch": getattr(policy, "arch", None),
                       "add_fp": getattr(policy, "add_fp", False),
                       "add_descriptor": getattr(policy, "add_descriptor", False)},
                      os.path.join(out_dir, "best.pt"))

        # Reuses the same values already computed for history/log_fn above — no extra
        # rollout/oracle work, just one more place they get written to.
        router_wandb.log_step(
            wandb_run, step=step, policy_loss=loss_info["policy_loss"],
            baseline_loss=loss_info["baseline_loss"], entropy=loss_info.get("entropy", 0.0),
            mean_reward=mean_reward,
            reward_std=reward_std, mean_similarity=float(np.mean(sims)),
            mean_improvement=float(np.mean(imps)),
            train_success_rate=train_success_rate, avg_timesteps=avg_timesteps,
            timesteps_std=timesteps_std, stop_immediately_rate=stop_immediately_rate,
            episode_lengths=timesteps_list,
            mean_objectives_improved=mean_objectives_improved,
            objectives_improved=objectives_improved_list,
            n_traj=len(flat), best_reward=best_reward, objective_stats=obj_stats)

        postfix = {"loss": f"{loss_info['loss']:.3f}", "reward": f"{mean_reward:.3f}",
                  "succ": f"{train_success_rate:.2f}", "sim": f"{np.mean(sims):.2f}",
                  "best": f"{best_reward:.3f}"}
        if entropy_coef_final is not None:
            postfix["ent_coef"] = f"{current_entropy_coef:.4f}"
        if min_similarity_final is not None:
            postfix["min_sim"] = f"{reward_fn.min_similarity:.3f}"
        pbar.set_postfix(postfix)

        if step % display_every == 0 or step == start_step + 1:
            _log(f"[router {step:05d}/{total_steps}] policy_loss:{loss_info['policy_loss']:.4f} "
                 f"baseline_loss:{loss_info['baseline_loss']:.4f} reward:{mean_reward:.4f} "
                 f"sim:{np.mean(sims):.3f} improved:{np.mean(imps):.3f} "
                 f"train_success:{train_success_rate:.3f} "
                 f"timesteps:{avg_timesteps:.2f} traj:{len(flat)} ({elapsed:.1f}m)")

        if step % ckpt_every == 0:
            torch.save(_resume_checkpoint(policy, opt, step, rng, sampler, best_reward,
                                          reward_ema, action_names, wandb_run, algo_state),
                      os.path.join(out_dir, "last.pt"))

    pbar.close()
    final_step = step if "step" in locals() else start_step   # loop body never ran (see guard above)
    torch.save(_resume_checkpoint(policy, opt, max(final_step, start_step), rng, sampler,
                                  best_reward, reward_ema, action_names, wandb_run, algo_state),
              os.path.join(out_dir, "last.pt"))
    return history


def _resume_checkpoint(policy, opt, step: int, rng: random.Random, sampler, best_reward: float,
                       reward_ema, action_names: List[str], wandb_run=None,
                       algo_state=None) -> dict:
    """Everything a later --resume needs: weights, optimizer momentum, the exact state of
    both RNGs in play plus the `EpochSampler`'s shuffle position (so resumed data
    sampling and action/dropout sampling continue the same draw sequence — see
    train_router's docstring), the running best/EMA reward
    (so a resumed session can't demote best.pt on its first step just because its
    own tracking restarted from scratch), the wandb run id (so --resume reconnects
    to the same run instead of forking a new one — see each entry point's main()),
    `action_names` (so --resume can hard-error on a task mismatch instead of silently
    reusing meaningless action indices — see `model.load_policy`'s docstring), and
    `algo_state` (opaque here — `algo_ppo.py`'s FIFO replay buffer; without this,
    --resume would silently start PPO back up with an empty buffer instead of the one
    it had accumulated)."""
    return {
        "policy_state_dict": policy.state_dict(),
        "optimizer_state_dict": opt.state_dict(),
        "step": step,
        "policy_arch": getattr(policy, "arch", None),
        "add_fp": getattr(policy, "add_fp", False),
        "add_descriptor": getattr(policy, "add_descriptor", False),
        "action_names": action_names,
        "wandb_run_id": wandb_run.id if wandb_run is not None else None,
        "rng_state": rng.getstate(),
        "sampler_state": sampler.state(),
        "torch_rng_state": {
            "cpu": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
        "best_reward": best_reward,
        "reward_ema": reward_ema,
        "algo_state": algo_state,
    }
