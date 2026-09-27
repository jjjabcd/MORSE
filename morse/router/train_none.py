"""
Router training entry point — `--traj_strategy none`: single stochastic rollout per
episode (`morse.router.agent.rollout`), no beam search.

The shared optimizer/checkpoint/wandb/loss loop lives in `morse.router.train_common`;
this module only supplies the none-specific trajectory collection and CLI. See
`morse.router.train_beam` for the beam-search counterpart.

Run through root `train.py` or a task-specific `scripts/*_train.sh` wrapper.
"""
import argparse
import functools
import os
from typing import Dict, List

import torch

from morse.router.agent import add_common_args, rollout, setup_runtime, task_action_names, _policy_device
from morse.router import train_common
from morse.router import wandb as router_wandb


def collect_trajectories(policy, encoder, editors: Dict[str, object], reward_fn,
                         batch: List[dict], action_names: List[str], *,
                         max_timesteps: int, K: int, device: str,
                         score_properties: bool = False, need_cache: bool = False,
                         editor_num_beams: int = 1):
    """Roll out `batch` (one stochastic trajectory per episode) and pair each with its
    terminal reward, flattened to
    `[(timesteps, reward, sim, improvement, source_smiles, objectives, dense_rewards,
    obj_stats), ...]` — the shape `train_common.train_router`'s loss loop expects.
    `source_smiles`/`objectives` aren't used by the loss; they're carried along so
    `--save_trajectories` can log a complete, self-contained record per episode.
    `dense_rewards` (per-timestep potential-based reward, see `agent.rollout`'s
    docstring) comes straight from rollout — `sum(dense_rewards[i]) == rewards[i]`
    exactly. `obj_stats` (`{objective: {"improved": bool, "delta": float}}`, from
    `reward_fn(..., return_objective_stats=True)`) feeds the per-objective
    success/improvement breakdown train_router logs to wandb/train_history.csv.

    `score_properties` is passed straight through to rollout — it costs real extra
    oracle calls, so the caller only turns it on for steps it's actually about to
    write to `--save_trajectories`.

    Returns `(flat, emb_cache)` — `emb_cache` is `None` unless `need_cache=True`, which
    `train_common.train_router` always passes (PPO needs it; see `agent.rollout`'s
    docstring for what it holds and why).
    """
    finals, traj, dense_rewards, emb_cache = rollout(
        policy, encoder, editors, batch, action_names, reward_fn,
        max_timesteps=max_timesteps, K=K, greedy=False, device=device,
        score_properties=score_properties, cache_emb=need_cache,
        editor_num_beams=editor_num_beams)
    # Single task per run since v4 (--task all dropped, see agent.task_action_names),
    # so every episode in `batch` always shares the same `objectives` -- one batched
    # reward_fn call, not a per-item fallback.
    rewards, sims, imps, obj_stats = reward_fn(
        finals, [b["source_smiles"] for b in batch], batch[0]["objectives"],
        return_objective_stats=True)
    flat = []
    for i in range(len(batch)):
        flat.append((traj[i], rewards[i], sims[i], imps[i],
                    batch[i]["source_smiles"], batch[i]["objectives"],
                    dense_rewards[i], obj_stats[i]))
    return flat, emb_cache


def main():
    from morse.router.model import ROUTER_POLICY_ARCHS, DEFAULT_POLICY_ARCH

    p = argparse.ArgumentParser(
        description="Train the multi-objective router with PPO + baseline "
                    "(--traj_strategy none: single stochastic rollout per episode).")
    p.add_argument("--data_dir", default="data/TRAIN_multi_prop")
    p.add_argument("--task", required=True, choices=["bdp", "bdq", "bpq"],
                   help=("which objective combination to train on: "
                         "bdp=bbbp+drd2+plogp, bdq=bbbp+drd2+qed, bpq=bbbp+plogp+qed. "
                         "'all' (pool all three) is no longer supported since v4 -- "
                         "the action space is task-specific now, so a shared policy "
                         "can't mix objective sets in one batch."))
    p.add_argument("--total_episodes", type=int, default=5000)
    p.add_argument("--batch_episodes", type=int, default=16)
    p.add_argument("--K", type=int, default=8)
    p.add_argument("--gamma", type=float, default=0.95)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--value_coef", type=float, default=0.5)
    p.add_argument("--entropy_coef", type=float, default=0.0,
                   help="entropy bonus coefficient (0.0 = off, matches pre-v4 behavior). "
                       "Subtracted from the loss (i.e. added to what's maximized) to "
                       "discourage the policy collapsing onto one action too early. "
                       "This is the *start* value when --entropy_coef_final is also "
                       "set (see it).")
    p.add_argument("--entropy_coef_final", type=float, default=None,
                   help="linearly decay entropy_coef from --entropy_coef (step 1) down "
                       "to this value (the final step) over the run. Default None = no "
                       "decay, --entropy_coef stays constant (pre-existing behavior). "
                       "A flat entropy bonus can keep fighting the reward gradient for "
                       "the whole run instead of just early exploration -- see "
                       "train_common.train_router's docstring for the motivating "
                       "observation (fp_v1's policy entropy sat at ~max the entire run).")
    p.add_argument("--min_similarity_final", type=float, default=None,
                   help="linearly move --min_similarity (the reward gate) from its "
                       "own value (step 1) to this value (the final step) over the "
                       "run. Default None = no schedule, --min_similarity stays "
                       "constant (pre-existing behavior). Typically used to ramp the "
                       "gate UP from something looser than the eventual target -- see "
                       "train_common.train_router's docstring for the motivating "
                       "observation (fp_v1's raw-property improvement rate was far "
                       "higher than its reward/success rate, with mean final "
                       "similarity sitting right at the min_similarity gate).")
    p.add_argument("--display_every", type=int, default=50)
    p.add_argument("--ckpt_every", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--policy_arch", default=None, choices=list(ROUTER_POLICY_ARCHS),
                   help=(f"RouterPolicy architecture (default: {DEFAULT_POLICY_ARCH}). "
                         "'original' = LayerNorm(embedding) concat LayerNorm(numeric) "
                         "-> 1-layer trunk (what every v1/v2 checkpoint used). "
                         "'no_numeric' = embedding only, no LayerNorm, 1-layer trunk "
                         "(score values reach the policy through the prompt text only). "
                         "Ignored (and a mismatch warned about) when --resume is set — "
                         "the checkpoint's own arch always wins, see detect_arch()."))
    p.add_argument("--add_fp", action="store_true",
                   help="concatenate the current molecule's ECFP4 fingerprint "
                       "(2048-dim, see state.compute_fingerprint) onto RouterPolicy's "
                       "trunk input, alongside whatever --policy_arch already feeds it. "
                       "Off by default. Custom addition (not part of ported COMA/RePO) — "
                       "see model.RouterPolicy's add_fp docstring for the motivation. "
                       "Independent of --add_descriptor (either, both, or neither). "
                       "Ignored (and a mismatch warned about) when --resume is set — "
                       "the checkpoint's own add_fp always wins, see detect_addons().")
    p.add_argument("--add_descriptor", action="store_true",
                   help="concatenate the current molecule's full ADMET-AI predicted-"
                       "property row (52-dim, see state.compute_descriptor) onto "
                       "RouterPolicy's trunk input. Off by default. Custom addition "
                       "(not part of ported COMA/RePO) — see model.RouterPolicy's "
                       "add_descriptor docstring for the motivation. Independent of "
                       "--add_fp (either, both, or neither). Ignored (and a mismatch "
                       "warned about) when --resume is set — the checkpoint's own "
                       "add_descriptor always wins, see detect_addons().")
    p.add_argument("--resume", default="", help="checkpoint to continue from (last.pt)")
    p.add_argument("--algorithm", default="ppo", choices=["ppo"],
                   help=("RL algorithm — PPO only (REINFORCE and GRPO were removed; "
                         "kept as a flag purely so existing launch scripts that pass "
                         "--algorithm ppo explicitly keep working). Clipped surrogate "
                         "+ a FIFO replay buffer of recent steps' trajectories "
                         "(--ppo_epochs/--clip_eps/--ppo_buffer_size) — see "
                         "algo_ppo.py for the actual math."))
    p.add_argument("--ppo_epochs", type=int, default=4,
                   help="gradient updates per collected/buffered batch")
    p.add_argument("--clip_eps", type=float, default=0.2,
                   help="clipped-surrogate epsilon")
    p.add_argument("--ppo_buffer_size", type=int, default=3,
                   help="replay buffer capacity, in units of \"steps' worth\" of "
                        "trajectories (not a raw trajectory count)")
    p.add_argument("--save_trajectories", action="store_true",
                   help=("dump full timestep-by-timestep trajectories (smiles/action/logp/"
                         "value per timestep) to <out_dir>/trajectories/step_NNNNN.jsonl. "
                         "Off by default — adds one JSONL write per logged step"))
    p.add_argument("--save_trajectories_every", type=int, default=1,
                   help="only log every Nth step when --save_trajectories is set")
    p.add_argument("--wandb", action="store_true",
                   help=("mirror the same per-step metrics train_history.csv gets "
                         "to a Weights & Biases run. Off by default; wandb is only "
                         "imported when this is passed, so skip `pip install \".[wandb]\"` "
                         "entirely if you never use it"))
    p.add_argument("--wandb_project", default="morse-router")
    p.add_argument("--wandb_entity", default="", help="wandb team/user namespace (optional)")
    add_common_args(p)
    args = p.parse_args()

    if args.traj_strategy != "none":
        p.error(f"train_none.py only supports --traj_strategy none (got "
                f"{args.traj_strategy!r}); use `python -m morse.router.train_beam` "
                f"for --traj_strategy beam")

    # Fail fast on a missing wandb install, before spending minutes loading the LLM
    # encoder below — the actual wandb.init() call happens later (it needs the resume
    # checkpoint's wandb_run_id first), this just makes sure the import will succeed.
    if args.wandb:
        router_wandb.try_import()

    from morse.router.model import RouterPolicy
    from morse.router.reward import MultiObjectiveReward
    from morse.router.utils import (encoder_label, load_dataset, resolve_out_dir,
                                    save_config, save_history_csv, task_dataset_path)

    out_dir = resolve_out_dir(args.task, encoder_label(args.encoder_model),
                              args.traj_strategy)
    save_config(out_dir, args)

    action_names = task_action_names(args.task)
    dataset = load_dataset([task_dataset_path(args.data_dir, args.task)])
    print(f"[router-train] task={args.task}: {len(dataset)} episodes, "
         f"action_names={action_names}", flush=True)
    print(f"[router-train] outputs -> {out_dir}", flush=True)

    encoder, editors = setup_runtime(args)
    dev = _policy_device(args)

    start_step, optimizer_state, rng_state, torch_rng_state, sampler_state = 0, None, None, None, None
    best_reward_init, reward_ema_init, wandb_run_id, algo_state_init = -1.0, None, None, None
    ckpt = None
    policy_arch = args.policy_arch or DEFAULT_POLICY_ARCH
    add_fp = args.add_fp
    add_descriptor = args.add_descriptor
    if args.resume:
        from morse.router.model import detect_arch, detect_addons
        ckpt = torch.load(args.resume, map_location=dev, weights_only=False)
        checkpoint_arch = detect_arch(ckpt["policy_state_dict"])
        if args.policy_arch is not None and args.policy_arch != checkpoint_arch:
            print(f"[router-train] --policy_arch={args.policy_arch!r} but "
                 f"{args.resume} is {checkpoint_arch!r} — using the checkpoint's arch "
                 f"(a state_dict shape mismatch isn't recoverable, so this always wins)",
                 flush=True)
        policy_arch = checkpoint_arch
        checkpoint_add_fp, checkpoint_add_descriptor = detect_addons(
            ckpt["policy_state_dict"], encoder.hidden_size, checkpoint_arch)
        if args.add_fp != checkpoint_add_fp or args.add_descriptor != checkpoint_add_descriptor:
            print(f"[router-train] --add_fp={args.add_fp!r} --add_descriptor="
                 f"{args.add_descriptor!r} but {args.resume} was trained with "
                 f"add_fp={checkpoint_add_fp!r} add_descriptor={checkpoint_add_descriptor!r} "
                 "— using the checkpoint's own values (a state_dict shape mismatch "
                 "isn't recoverable, so this always wins)", flush=True)
        add_fp = checkpoint_add_fp
        add_descriptor = checkpoint_add_descriptor
        ckpt_action_names = ckpt.get("action_names")
        if ckpt_action_names is not None and ckpt_action_names != action_names:
            raise ValueError(
                f"{args.resume} was trained with action_names={ckpt_action_names!r}, "
                f"but --task {args.task!r} means {action_names!r} — these are the same "
                "length but mean different things per index (unlike a --policy_arch "
                "mismatch, this can't be caught by state_dict shape alone), so this "
                "resume would silently run with meaningless action semantics. Use the "
                "matching --task.")
        elif ckpt_action_names is None:
            print(f"[router-train] WARNING: {args.resume} has no saved action_names "
                 "(predates the task-specific action space) — cannot verify it matches "
                 f"--task {args.task!r}. Proceeding on trust.", flush=True)

    policy = RouterPolicy(hidden_size=encoder.hidden_size, dropout=args.dropout,
                          n_actions=len(action_names),
                          arch=policy_arch, add_fp=add_fp,
                          add_descriptor=add_descriptor).to(dev)

    if args.resume:
        policy.load_state_dict(ckpt["policy_state_dict"])
        optimizer_state = ckpt.get("optimizer_state_dict")
        rng_state = ckpt.get("rng_state")
        torch_rng_state = ckpt.get("torch_rng_state")
        sampler_state = ckpt.get("sampler_state")
        best_reward_init = ckpt.get("best_reward", -1.0)
        reward_ema_init = ckpt.get("reward_ema")
        wandb_run_id = ckpt.get("wandb_run_id")
        algo_state_init = ckpt.get("algo_state")
        if algo_state_init is not None:
            # torch.load(..., map_location=dev) above remapped the buffer's cached
            # emb/numeric tensors onto dev; they need to be back on CPU before this
            # run adds any freshly-collected (CPU) entries to the same buffer -- see
            # fix_buffer_device's docstring.
            from morse.router.algo_ppo import fix_buffer_device
            algo_state_init = fix_buffer_device(algo_state_init)
        start_step = int(ckpt.get("step", 0))
        rng_note = ("rng_state restored" if rng_state is not None else
                   "rng_state MISSING — checkpoint predates resume support, "
                   "data draws will restart from the seed")
        print(f"[router-train] resumed from {args.resume} at step {start_step} ({rng_note})",
              flush=True)
        if algo_state_init is None:
            print("[router-train] checkpoint has no saved PPO replay buffer (predates "
                 "ppo support) — starting with an empty buffer", flush=True)

    wandb_run = router_wandb.init_run(args, wandb_run_id)

    n_params = sum(p_.numel() for p_ in policy.parameters() if p_.requires_grad)
    print(f"[router-train] policy params: {n_params:,} (Qwen frozen, "
          f"hidden_size={encoder.hidden_size}, arch={policy_arch!r}, "
          f"add_fp={add_fp!r}, add_descriptor={add_descriptor!r})", flush=True)

    reward_fn = MultiObjectiveReward(min_similarity=args.min_similarity)
    collect_fn = functools.partial(
        collect_trajectories, policy, encoder, editors, reward_fn,
        action_names=action_names, max_timesteps=args.max_timesteps, K=args.K, device=dev,
        editor_num_beams=args.editor_num_beams)

    algo_kwargs = dict(ppo_epochs=args.ppo_epochs, clip_eps=args.clip_eps,
                       ppo_buffer_size=args.ppo_buffer_size)

    history = train_common.train_router(
        policy, dataset, out_dir=out_dir, action_names=action_names,
        collect_trajectories_fn=collect_fn, strategy_label="none",
        algo_kwargs=algo_kwargs,
        total_episodes=args.total_episodes, batch_episodes=args.batch_episodes,
        gamma=args.gamma, lr=args.lr,
        grad_clip=args.grad_clip, value_coef=args.value_coef,
        entropy_coef=args.entropy_coef, entropy_coef_final=args.entropy_coef_final,
        reward_fn=reward_fn, min_similarity_final=args.min_similarity_final,
        display_every=args.display_every, ckpt_every=args.ckpt_every,
        seed=args.seed, start_step=start_step, optimizer_state=optimizer_state,
        rng_state=rng_state, torch_rng_state=torch_rng_state, sampler_state=sampler_state,
        best_reward_init=best_reward_init, reward_ema_init=reward_ema_init,
        algo_state_init=algo_state_init,
        save_trajectories=args.save_trajectories,
        save_trajectories_every=args.save_trajectories_every, wandb_run=wandb_run)

    save_history_csv(os.path.join(out_dir, "train_history.csv"), train_common.HISTORY_HEADER,
                     history)
    print(f"[router-train] wrote {out_dir}/train_history.csv "
          f"({len(history)} steps)", flush=True)

    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
