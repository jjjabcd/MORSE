"""
Router agent: the environment loop over the specialized editors.

The agent acts in an MDP where the state is (instruction, current molecule) and the
action is one of THIS TASK's objective `morse.editor` adapters or `stop` (task-specific
action space, no masking — see `task_action_names`). Each non-stop action runs that
adapter on the current molecule and adopts the best of its K candidates, ranked by the
real multi-objective reward against the episode's source molecule (not just that
action's own property); the episode ends on `stop` or when the timestep budget
(`--max_timesteps`) runs out.

    instruction + molecule -> policy -> action (editor adapter | stop)
                                 |
                     editors[action].optimize(molecule, K)
                                 |
                            next molecule -> policy -> ...

Episodes in a batch advance in lockstep so that each timestep's state-encoder forward is
a single batched call — the frozen encoder, not the editors, dominates rollout cost.

This module is a library (rollout/step_env/setup_runtime) — for generation or
evaluation with a trained policy, see `morse.router.evaluate` (`--input` or
`--test_dir`) or the task-specific scripts under the repository's `scripts/` directory.
"""
import argparse
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from morse.router.state import (RouterState, PROPERTY_ORDER, SCORERS, build_state,
                                compute_fingerprint, compute_descriptor)

STOP_ACTION = "stop"

# Every task combination in this dataset keeps bbbp and excludes exactly one of
# qed/drd2/plogp (see data/TRAIN_multi_prop/*.json) — derived from PROPERTY_ORDER
# so the per-task ordering stays consistent with every other place properties are
# ordered (reward.py/state.py/train_common.py's per-property breakdown columns).
TASK_EXCLUDED_PROPERTY = {"bdp": "qed", "bdq": "plogp", "bpq": "drd2"}


def task_action_names(task: str) -> List[str]:
    """This task's action space: its 3 objective editors (in PROPERTY_ORDER) + stop —
    always legal, no masking needed (replaces the old fixed 5-action + mask scheme).
    `--task all` is no longer supported: pooling
    bdp/bdq/bpq into one batch would mean action index 0 means a different property
    per row, which a single shared policy_head can't represent."""
    if task not in TASK_EXCLUDED_PROPERTY:
        raise ValueError(f"unknown task {task!r}; choose one of "
                         f"{list(TASK_EXCLUDED_PROPERTY)} ('all' is not supported)")
    excluded = TASK_EXCLUDED_PROPERTY[task]
    return [p for p in PROPERTY_ORDER if p != excluded] + [STOP_ACTION]


def editor_actions(task: str) -> List[str]:
    """This task's 3 editor actions (its action space minus `stop`) — what `build_editors`
    needs to know which adapters to actually load."""
    return [a for a in task_action_names(task) if a != STOP_ACTION]


def step_env(cur_smiles: str, action: str, editors: Dict[str, object], K: int, *,
            objectives: List[str], source_smiles: str, reward_fn, prev_phi: float,
            num_beams: int = 1) -> Tuple[str, float]:
    """Apply one editor to `cur_smiles`, returning `(next_molecule, phi)` where
    `phi = reward_fn(next_molecule, source_smiles, objectives)` — the same potential
    function Φ that dense-reward shaping uses (see algo_ppo.py's module docstring),
    so this call doubles as both the candidate ranking criterion and the
    dense-reward signal for this timestep, at no extra oracle cost.

    Ranking by the real multi-objective reward against the episode's source molecule
    (not just this action's own property, as it used to) means an edit is only picked
    if it actually advances the task as a whole.
    `num_beams=1` (default) generates K candidates by the editor's original multinomial
    sampling (K independently-sampled z's), unchanged; `num_beams>1` ignores K and
    generates `num_beams` candidates instead — one z, beam search around it, every
    hypothesis kept (not a log-prob-collapsed winner; see
    `morse.editor.model.TransformerSmilesVAE.molecular_transform`'s docstring for why
    K and num_beams replace rather than compose with each other) — so this function's
    own top-1 ranking, which stays reward-based either way, picks from the whole pool
    beam search paid for. `prev_phi`
    is Φ(s_{t-1}) (0.0 at episode start — Φ(source, source) is exactly 0 via reward.py's
    own no-op gate, no call needed to know that); when the molecule doesn't change
    (`stop`, or every candidate was invalid) Φ can't have changed either, so `prev_phi`
    is returned straight back with zero extra reward_fn calls.
    """
    if action == STOP_ACTION:
        return cur_smiles, prev_phi
    result = editors[action].optimize(cur_smiles, K=K, num_beams=num_beams)
    candidates = [c["smiles"] for c in result["candidates"]]
    if not candidates:
        return cur_smiles, prev_phi
    if "bbbp" in objectives:
        from morse.router.state import bbbp_warm
        try:
            bbbp_warm(candidates)
        except Exception:
            pass
    rewards, sims, _imps = reward_fn(candidates, [source_smiles] * len(candidates),
                                     objectives, return_components=True)
    # Reward alone ties at exactly 0.0 for every candidate below min_similarity (see
    # reward.py's hard gate) -- in practice this is the common case, not an edge case
    # (K candidates rarely clear the gate), so an unbroken tie would silently fall back
    # to whatever order `candidates` happens to be in. Similarity as an explicit
    # secondary key makes that fallback deliberate instead of incidental, and keeps
    # this consistent with train_beam.py's beam-width survivor selection (same
    # (reward, sim) tie-break there -- see its collect_trajectories).
    best_idx = int(max(range(len(candidates)), key=lambda k: (rewards[k], sims[k])))
    return candidates[best_idx], float(rewards[best_idx])


def rollout(policy, encoder, editors: Dict[str, object], batch: List[dict],
            action_names: List[str], reward_fn, max_timesteps: int = 6, K: int = 8,
            greedy: bool = False, device: str = "cuda:0", score_properties: bool = False,
            cache_emb: bool = False, editor_num_beams: int = 1, temperature: float = 1.0):
    """Run one episode per batch element, advancing all live episodes in lockstep.

    Returns `(final_smiles, trajectories, dense_rewards, emb_cache)`. Each trajectory is
    a list of `(logprob, value, action_name, smiles_before, smiles_after, properties,
    entropy)` — logprob/value/entropy keep their graph so `algo_*.py` can build the loss
    directly from them; the two SMILES strings are plain Python values (for
    `--save_trajectories`, see `utils.save_trajectories_jsonl`). `action_names` is this
    run's task-specific action space (see `task_action_names`) — every entry is always
    legal, there is no mask anymore.

    `dense_rewards` is a per-episode list of per-timestep floats, `r_t = Φ(s_t) -
    Φ(s_{t-1})` (potential-based reward shaping, `Φ(s) = reward_fn(s, source, objectives)`)
    — aligned 1:1 with that episode's trajectory. `algo_ppo.py` sums
    these backward-discounted into a standard return; `sum(dense_rewards[i]) == Φ(final
    molecule)` exactly (telescoping sum), which is the same terminal reward this MDP used
    before dense rewards existed. Computed as a byproduct of `step_env`'s candidate
    ranking (see its docstring) — no separate oracle pass.

    `properties` is `None` unless `score_properties=True`, in which case it's
    `{prop: {"score": float, "improved": bool}, ...}` for that episode's own
    `objectives` only. `"improved"` compares this timestep's score against that
    episode's `source_smiles` baseline (scored once, up front, per episode) — the same
    "improved" semantics `reward.py`'s `obj_stats` uses for the terminal molecule, just
    readable at every intermediate timestep too. This is a diagnostic extra on top of
    the single-property `reward_fn` scores `step_env` already computes for ranking —
    off by default; `train_none.py` turns it on only for steps it's actually about to
    write to `--save_trajectories`.

    `emb_cache` is `None` unless `cache_emb=True`, in which case it's a per-episode list
    of `{"emb", "numeric", "fp", "descriptor", "action_idx"}` dicts (one per timestep, `.detach()`ed
    and moved to CPU), aligned 1:1 with that episode's `trajectories` entry. Only
    training (`algo_ppo.py`) needs this — it re-runs `RouterPolicy`'s (cheap, tiny)
    heads on these cached inputs across `ppo_epochs` without re-paying the frozen
    encoder's forward pass. Off by default (cache_emb=False) so eval/generate pay
    zero memory cost for a cache they never use.

    `temperature` (default 1.0 = no-op) only rescales the distribution `actions` is
    drawn from when `greedy=False` (`Categorical(logits=logits/temperature)`) — an
    eval-only diagnostic knob (see `evaluate.py --temperature`), never meant to be
    passed non-1.0 during training. `logp`/`entropy` in the returned trajectory are
    still computed from the *unscaled* `logits` (the true policy's own distribution),
    not the temperature-adjusted one — training math (which never sets temperature!=1)
    is therefore untouched either way, and eval callers get the real policy's own
    logp/entropy alongside an action that was sampled more/less greedily than the
    policy's own probabilities would. temperature<1 sharpens the distribution toward
    greedy (0 collapses to it exactly); temperature>1 flattens it toward uniform.
    """
    from morse.router.state import bbbp_warm, SCORERS

    n = len(batch)
    cur = [item["source_smiles"] for item in batch]
    traj: List[List[Tuple]] = [[] for _ in range(n)]
    dense_rewards: List[List[float]] = [[] for _ in range(n)]
    emb_cache: Optional[List[List[dict]]] = [[] for _ in range(n)] if cache_emb else None
    prev_phi = [0.0] * n     # Φ(source, source) == 0 exactly, via reward.py's no-op gate
    done = [False] * n

    ref_props: Optional[List[Dict[str, float]]] = None
    if score_properties:
        try:
            bbbp_warm([item["source_smiles"] for item in batch])
        except Exception:
            pass
        ref_props = [{p: SCORERS[p](item["source_smiles"]) for p in item["objectives"]}
                    for item in batch]

    for t in range(max_timesteps):
        active = [i for i in range(n) if not done[i]]
        if not active:
            break

        states = [RouterState(batch[i]["instruction_template"], cur[i],
                              batch[i]["objectives"], t, max_timesteps) for i in active]
        built = [build_state(s) for s in states]
        texts = [b[0] for b in built]
        numeric = torch.tensor([b[1] for b in built], dtype=torch.float32, device=device)
        # Always computed and passed, like `numeric` -- cheap (pure RDKit, no oracle
        # calls), and RouterPolicy.forward decides whether to actually use it based on
        # its own `add_fp`, so this function never needs to know which policy it holds.
        fp = torch.tensor([compute_fingerprint(cur[i]) for i in active],
                          dtype=torch.float32, device=device)
        # Same idea, but NOT free like fp -- it's the ADMET-AI service call, though
        # usually already warmed by the previous timestep's post-step bbbp_warm below
        # (this timestep's `cur[i]` IS last timestep's `smiles_after`), so this rarely
        # triggers its own round-trip. RouterPolicy.forward again decides whether its
        # own `add_descriptor` actually uses it.
        descriptor = torch.tensor([compute_descriptor(cur[i]) for i in active],
                                  dtype=torch.float32, device=device)

        emb = encoder.encode(texts).to(device)
        logits, values = policy(emb, numeric=numeric, fp=fp, descriptor=descriptor)
        logp = F.log_softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(logits=logits)

        if greedy:
            actions = logits.argmax(dim=-1)
        elif temperature != 1.0:
            actions = torch.distributions.Categorical(logits=logits / temperature).sample()
        else:
            actions = dist.sample()
        entropy = dist.entropy()

        step_results = []
        for row, i in enumerate(active):
            a_idx = int(actions[row].item())
            a_name = action_names[a_idx]
            smiles_before = cur[i]

            smiles_after, phi = step_env(
                smiles_before, a_name, editors, K,
                objectives=batch[i]["objectives"], source_smiles=batch[i]["source_smiles"],
                reward_fn=reward_fn, prev_phi=prev_phi[i], num_beams=editor_num_beams)
            r_t = phi - prev_phi[i]
            prev_phi[i] = phi
            cur[i] = smiles_after

            if a_name == STOP_ACTION or t == max_timesteps - 1:
                done[i] = True

            step_results.append((i, logp[row, a_idx], values[row], a_name,
                                 smiles_before, smiles_after, entropy[row], r_t))

            if cache_emb:
                emb_cache[i].append({
                    "emb": emb[row].detach().cpu(),
                    "numeric": numeric[row].detach().cpu(),
                    "fp": fp[row].detach().cpu(),
                    "descriptor": descriptor[row].detach().cpu(),
                    "action_idx": a_idx,
                })

        if score_properties:
            try:
                bbbp_warm([r[5] for r in step_results])
            except Exception:
                pass
        for i, step_logp, step_value, a_name, smiles_before, smiles_after, step_entropy, r_t in step_results:
            if score_properties:
                props = {}
                for p in batch[i]["objectives"]:
                    score = SCORERS[p](smiles_after)
                    props[p] = {"score": score, "improved": score > ref_props[i][p]}
            else:
                props = None
            traj[i].append((step_logp, step_value, a_name, smiles_before, smiles_after,
                           props, step_entropy))
            dense_rewards[i].append(r_t)

    return cur, traj, dense_rewards, emb_cache


# --------------------------------------------------------------------------- #
# Shared setup helpers, also used by beam.py / train_none.py / train_beam.py / evaluate.py
# --------------------------------------------------------------------------- #
def build_editors(checkpoints: str, devices: Dict[str, str],
                  actions: List[str]) -> Dict[str, object]:
    """Load only this task's editors (its 3 objective adapters), each on its own
    configured GPU — a task never touches the 4th property's editor, so loading it
    would just waste a full LoRA-adapted model copy's worth of VRAM.

    Loaded once per run and reused for every timestep — each optimizer holds a full copy of
    the foundation, so re-loading per timestep would dominate rollout time.
    """
    from morse.editor.inference import COMAGPTOptimizer
    return {
        action: COMAGPTOptimizer.from_checkpoints(checkpoints, benchmark=action,
                                                  device=devices[action])
        for action in actions
    }


def editor_devices_from_args(args) -> Dict[str, str]:
    return {"qed": args.qed_editor, "drd2": args.drd2_editor,
            "plogp": args.plogp_editor, "bbbp": args.bbbp_editor}


def add_common_args(p: argparse.ArgumentParser) -> None:
    """Arguments shared by train / generate / evaluate."""
    from morse.router.model import DEFAULT_ENCODER, DEFAULT_LLM_CACHE, SUPPORTED_ENCODERS

    p.add_argument("--checkpoints", default="ckpts/editor", help="editor checkpoint root")
    p.add_argument("--encoder_model", "--qwen_model", dest="encoder_model",
                   default=DEFAULT_ENCODER,
                   help=("HF id of the frozen state encoder. Vetted: "
                         + ", ".join(SUPPORTED_ENCODERS)
                         + ". Any other causal LM also works — RouterPolicy sizes itself "
                           "from the model's hidden_size."))
    p.add_argument("--llm_cache_dir", default=DEFAULT_LLM_CACHE,
                   help="where encoder weights are stored/downloaded (gitignored)")
    p.add_argument("--max_length", type=int, default=512, help="encoder truncation length")
    p.add_argument("--max_timesteps", type=int, default=6,
                   help="max router timesteps (edit actions) per episode before it's "
                        "cut off, distinct from an --total_episodes/--batch_episodes "
                        "training step")
    p.add_argument("--min_similarity", type=float, default=0.4,
                   help="reward similarity gate (COMA Eq. 8 default)")
    p.add_argument("--traj_strategy", default="none", choices=["none", "beam"])
    p.add_argument("--beam_width", type=int, default=2)
    p.add_argument("--editor_num_beams", type=int, default=1,
                   help="editor decode beam width per K-slot (1 = sampling path; "
                       ">1 = opt-in beam-search decode mode)")
    p.add_argument("--router_device", default="cuda:0",
                   help="Qwen encoder + RouterPolicy ('auto' shards Qwen across GPUs)")
    p.add_argument("--qed_editor", default="cuda:1")
    p.add_argument("--drd2_editor", default="cuda:1")
    p.add_argument("--plogp_editor", default="cuda:1")
    p.add_argument("--bbbp_editor", default="cuda:1")
    p.add_argument("--bbbp_device", default="",
                   help="GPU for the BBBP scorer subprocess, or 'cpu' to hide GPUs from it")


def setup_runtime(args):
    """Common startup: pin the bbbp scorer, load the encoder, load this task's editors."""
    from morse.router.model import LLMStateEncoder
    from morse.router.state import set_bbbp_device

    if args.bbbp_device:
        set_bbbp_device(args.bbbp_device)

    encoder = LLMStateEncoder(args.encoder_model, device=args.router_device,
                              max_length=args.max_length,
                              cache_dir=args.llm_cache_dir)
    print(f"[router] encoder={args.encoder_model} hidden_size={encoder.hidden_size} "
          f"cache={encoder.cache_dir}", flush=True)
    editors = build_editors(args.checkpoints, editor_devices_from_args(args),
                            editor_actions(args.task))
    return encoder, editors


def _policy_device(args) -> str:
    """Where RouterPolicy lives. With --router_device auto, Qwen is sharded and its
    output lands on some device Accelerate picked, so put the head on cuda:0."""
    return "cuda:0" if args.router_device == "auto" else args.router_device


# Generation/evaluation CLI lives in morse.router.evaluate now (merged --input and
# --test_dir modes into one script, see its module docstring) -- this module stays a
# pure library (rollout/step_env/setup_runtime), imported by train_none.py,
# train_beam.py, and evaluate.py alike.
