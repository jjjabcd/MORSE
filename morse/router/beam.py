"""
Beam search over router trajectories — the alternative to single-path rollout,
selected with --traj_strategy beam.

At each timestep, every surviving beam **across the whole batch** (not one seed at a
time) is expanded over all legal actions in a single encoder+policy forward pass — the
same lockstep-batching `agent.rollout` uses for `--traj_strategy none` — and the top
`beam_width` are kept **within each seed** (never across seeds: one seed's candidates
never compete against another seed's for survival). Ranking is controlled by
`beam_score`:

- `"policy"` (default): cumulative action log-probability plus the critic's value
  estimate of where the beam ended up. Log-probability alone would let a
  badly-initialized policy's preferences decide everything early in training, while
  value alone would ignore what the policy has actually learned to prefer.
- `"reward"`: the actual MuMo reward (`morse.router.reward.MultiObjectiveReward`),
  scored for every expanded candidate at every timestep (not just post-prune survivors,
  since the score is what decides who survives) — strictly more oracle calls than
  `"policy"`. Still a greedy/myopic signal either way: an edit that looks worse right
  now but sets up a better molecule two timesteps later can still get pruned, because
  nothing about ranking candidates timestep-by-timestep can see that far ahead.

This "beam" (which action-SEQUENCE hypotheses survive across timesteps) is a different
axis from `step_env`'s own K-candidate top-1 selection for a single action within one
timestep (see agent.py) — the two compose, they don't conflict.

Since v4, training only keeps the single best-by-reward survivor per seed (not all
`beam_width` of them) — see `train_beam.py::collect_trajectories`, this module still
returns every survivor. During generation/evaluation only the highest-reward survivor
was already kept, as in ordinary beam-search inference — so v4's change makes training
and generation symmetric where they used to differ.
"""
from typing import Dict, List

import torch
import torch.nn.functional as F

from morse.router.agent import STOP_ACTION, step_env
from morse.router.state import (RouterState, build_state, bbbp_warm, SCORERS,
                                compute_fingerprint, compute_descriptor)


def beam_rollout(policy, encoder, editors: Dict[str, object], batch: List[dict],
                 action_names: List[str], reward_fn, beam_width: int = 2,
                 max_timesteps: int = 6, K: int = 8, device: str = "cuda:0",
                 score_properties: bool = False, beam_score: str = "policy",
                 cache_emb: bool = False, editor_num_beams: int = 1) -> List[List[dict]]:
    """Run beam search for the whole batch in lockstep, one shared encoder+policy call
    per timestep across every seed's active beams (mirrors `agent.rollout`'s batching)
    — not one call per seed. Pruning stays strictly per-seed regardless: each seed's
    candidates are ranked and truncated to `beam_width` only against each other, never
    against another seed's. `action_names` is this run's task-specific action space
    (see `agent.task_action_names`) — every entry is always legal, no mask.

    Returns, per batch element (in `batch` order), its surviving beams as
    {"smiles": final molecule, "timesteps": [(logprob, value, action_name,
    smiles_before, smiles_after, properties, entropy), ...], "done": bool,
    "reward_info": dict or None, "seed_idx": int, "prev_phi": float,
    "dense_rewards": [float, ...]}. The logprob/value/entropy tensors keep their graph
    so `algo_*.py` can reuse them directly; the two SMILES strings are plain Python
    values, for `--save_trajectories` (see utils.save_trajectories_jsonl). `seed_idx` is
    internal bookkeeping (which `batch` element a beam belongs to, needed now that
    beams from every seed are processed in one flat list) — callers only ever see it
    already grouped back under the right `batch` position via the returned nesting.

    `dense_rewards` is `r_t = Φ(s_t) - Φ(s_{t-1})` per timestep (potential-based
    shaping, `Φ(s) = reward_fn(s, source, objectives)`) — computed as a byproduct of
    `step_env`'s own candidate ranking (see its docstring), tracked per-BEAM (not per
    seed) since beams within one seed diverge onto different Φ trajectories once their
    action sequences differ. `prev_phi` is that beam's running Φ(s_t), threaded forward
    exactly like `"timesteps"`/`"emb_cache"` — a fresh list/value on every expansion,
    never mutated in place, so a pruned-away candidate's history is simply discarded
    with everything else about it.

    `properties` is `None` unless `score_properties=True`, in which case it's
    `{prop: {"score": float, "improved": bool}, ...}` for that beam's own seed's
    `objectives` only (the action mask already restricts what this seed can act on, so
    a bdp beam's saved trajectory showing a "qed" entry it can never touch would just be
    noise) — scored only for beams that survive pruning each timestep (not the full
    expanded set), so a pruned-away branch never costs an oracle call. `"improved"`
    compares against that seed's `source_smiles` baseline (scored once, up front),
    same semantics as `agent.rollout`'s `properties` (see its docstring) and
    `reward.py`'s terminal `obj_stats`, just readable at every surviving timestep, not
    only the end. Still real added cost for survivors, on top of what step_env already
    spends ranking K candidates; off by default, train_beam.py turns it on only for
    steps it's actually about to write to `--save_trajectories`.

    `beam_score` selects the pruning signal — `"policy"` (default, see `_beam_score`)
    or `"reward"` (every expanded candidate gets scored by actual reward before
    sorting, not just the post-prune survivors, since the score is what decides who
    survives). A beam's `reward_info` (`{"reward", "sim", "improvement", "obj_stats",
    "gen_props"}`) is computed once and cached on first scoring — an already-`done`
    beam carried forward unchanged in later rounds keeps the same dict object, so it is
    never rescored. `reward_fn` takes one shared `objectives` list per call (not one
    per row), so fresh candidates are grouped by their seed's objectives tuple before
    scoring — in the common case (every real training run trains one fixed task) this
    is a single group, i.e. one batched call across the whole batch's fresh candidates.
    When both `beam_score="reward"` and `score_properties=True`, `gen_props` (already
    computed for the objectives this episode optimizes, same set `properties` now
    reports exclusively) is reused directly for `properties` instead of a second oracle
    pass — full elimination, not just reduction, of that would-be-redundant scoring
    (unlike before this only needed to fill in the *other* three properties, which no
    longer get scored or saved at all). Falls back to a fresh `SCORERS[p]` call only for
    the rare candidate `gen_props` came back `None` for (a degenerate case reward.py's
    own early-exit short-circuits on — invalid SMILES, a no-op edit, or a molecule
    reward.py's `min_similarity` gate rejected).

    `cache_emb=True` makes every returned beam dict also carry an `"emb_cache"` key: a
    list of `{"emb", "numeric", "fp", "descriptor", "action_idx"}` dicts (`.detach()`ed and moved to
    CPU), one per timestep, aligned 1:1 with that beam's own `"timesteps"` list --
    extended in lockstep with it every time a candidate survives a prune, so a
    surviving beam's cache only ever covers the path that actually survived (a
    pruned-away candidate's cache is discarded along with everything else about it).
    Same dict shape as `agent.rollout`'s `emb_cache` (see its docstring) -- training
    (`algo_ppo.py`) needs this to re-run RouterPolicy's cheap trunk+heads across
    `ppo_epochs` without re-paying the frozen encoder's forward pass. `emb_cache` stays
    `[]` on every beam when `cache_emb=False` (the default), so eval/generate callers
    of `beam_rollout` pay zero cost for a cache they never use.
    """
    if beam_score not in ("policy", "reward"):
        raise ValueError(f"beam_score must be 'policy' or 'reward', got {beam_score!r}")
    if reward_fn is None:
        raise ValueError("reward_fn is required (step_env's candidate ranking and "
                         "dense-reward Φ both need it, regardless of beam_score)")

    n = len(batch)
    beams_per_seed: List[List[dict]] = [
        [{"smiles": batch[i]["source_smiles"], "timesteps": [], "done": False,
         "reward_info": None, "seed_idx": i, "emb_cache": [], "prev_phi": 0.0,
         "dense_rewards": []}]
        for i in range(n)
    ]
    # Per-seed baseline (source molecule's own objective scores), scored once up front
    # so every survivor's "improved" flag below is cheap -- see agent.rollout's matching
    # comment. Only this seed's own objectives -- see beam_rollout's docstring on why
    # `properties` no longer carries the other three.
    ref_props_per_seed = None
    if score_properties:
        try:
            bbbp_warm([item["source_smiles"] for item in batch])
        except Exception:
            pass
        ref_props_per_seed = [{p: SCORERS[p](batch[i]["source_smiles"])
                              for p in batch[i]["objectives"]} for i in range(n)]

    for t in range(max_timesteps):
        active = [b for seed_beams in beams_per_seed for b in seed_beams if not b["done"]]
        if not active:
            break

        states = [RouterState(batch[b["seed_idx"]]["instruction_template"], b["smiles"],
                              batch[b["seed_idx"]]["objectives"], t, max_timesteps)
                 for b in active]
        built = [build_state(s) for s in states]
        texts = [b[0] for b in built]
        numeric = torch.tensor([b[1] for b in built], dtype=torch.float32, device=device)
        # Always computed and passed, like `numeric` -- see agent.rollout's matching
        # comment (same reasoning: cheap, and RouterPolicy.forward decides whether to
        # use it based on its own add_fp).
        fp = torch.tensor([compute_fingerprint(b["smiles"]) for b in active],
                          dtype=torch.float32, device=device)
        # Same idea, see agent.rollout's matching comment -- not free like fp, but
        # usually already warmed by the bbbp_warm call below from a previous timestep.
        descriptor = torch.tensor([compute_descriptor(b["smiles"]) for b in active],
                                  dtype=torch.float32, device=device)

        emb = encoder.encode(texts).to(device)          # one call, whole batch
        logits, values = policy(emb, numeric=numeric, fp=fp, descriptor=descriptor)
        logp = F.log_softmax(logits, dim=-1)
        entropy = torch.distributions.Categorical(logits=logits).entropy()

        # finished beams carry over unchanged, per seed
        expanded_per_seed = [[b for b in beams_per_seed[i] if b["done"]] for i in range(n)]
        for row, beam in enumerate(active):
            seed_idx = beam["seed_idx"]
            objectives = batch[seed_idx]["objectives"]
            source_smiles = batch[seed_idx]["source_smiles"]
            for a_idx, a_name in enumerate(action_names):
                smiles_before = beam["smiles"]
                smiles_after, phi = step_env(
                    smiles_before, a_name, editors, K,
                    objectives=objectives, source_smiles=source_smiles,
                    reward_fn=reward_fn, prev_phi=beam["prev_phi"],
                    num_beams=editor_num_beams)
                r_t = phi - beam["prev_phi"]
                done_flag = (a_name == STOP_ACTION) or (t == max_timesteps - 1)
                # properties filled in below, only for survivors of the prune.
                step = (logp[row, a_idx], values[row], a_name, smiles_before,
                       smiles_after, None, entropy[row])
                if cache_emb:
                    step_cache = {
                        "emb": emb[row].detach().cpu(),
                        "numeric": numeric[row].detach().cpu(),
                        "fp": fp[row].detach().cpu(),
                        "descriptor": descriptor[row].detach().cpu(),
                        "action_idx": a_idx,
                    }
                    new_emb_cache = beam["emb_cache"] + [step_cache]
                else:
                    new_emb_cache = beam["emb_cache"]   # stays [] the whole run
                expanded_per_seed[seed_idx].append({
                    "smiles": smiles_after, "timesteps": beam["timesteps"] + [step],
                    "done": done_flag, "reward_info": None, "seed_idx": seed_idx,
                    "emb_cache": new_emb_cache, "prev_phi": phi,
                    "dense_rewards": beam["dense_rewards"] + [r_t]})

        if beam_score == "reward":
            all_fresh = [b for lst in expanded_per_seed for b in lst
                        if b["reward_info"] is None]
            by_objectives: Dict[tuple, list] = {}
            for b in all_fresh:
                key = tuple(batch[b["seed_idx"]]["objectives"])
                by_objectives.setdefault(key, []).append(b)
            for objs, group in by_objectives.items():
                cand = [b["smiles"] for b in group]
                refs = [batch[b["seed_idx"]]["source_smiles"] for b in group]
                out = reward_fn(cand, refs, list(objs), return_objective_stats=True,
                                return_gen_props=score_properties)
                if score_properties:
                    rewards, sims, imps, obj_stats, gen_props_list = out
                else:
                    rewards, sims, imps, obj_stats = out
                    gen_props_list = [None] * len(group)
                for b, r, s, im, ostat, gp in zip(group, rewards, sims, imps,
                                                  obj_stats, gen_props_list):
                    b["reward_info"] = {"reward": r, "sim": s, "improvement": im,
                                        "obj_stats": ostat, "gen_props": gp}
            for lst in expanded_per_seed:
                lst.sort(key=lambda b: b["reward_info"]["reward"], reverse=True)
        else:
            for lst in expanded_per_seed:
                lst.sort(key=_beam_score, reverse=True)

        beams_per_seed = [lst[:beam_width] for lst in expanded_per_seed]

        if score_properties:
            all_fresh_props = [b for lst in beams_per_seed for b in lst
                              if b["timesteps"] and b["timesteps"][-1][5] is None]
            if all_fresh_props:
                after_list = [b["timesteps"][-1][4] for b in all_fresh_props]
                try:
                    bbbp_warm(after_list)
                except Exception:
                    pass
                for b in all_fresh_props:
                    seed_idx = b["seed_idx"]
                    objs = batch[seed_idx]["objectives"]
                    last = b["timesteps"][-1]
                    # "reward" mode already scored this survivor's own objectives as a
                    # byproduct of ranking it (gen_props) -- reuse instead of a second
                    # oracle pass; gp can still be None for a degenerate candidate the
                    # reward call short-circuited on (invalid/no-op/below
                    # min_similarity, see reward.py), hence the fallback.
                    gp = (b["reward_info"]["gen_props"] if beam_score == "reward"
                         else None)
                    if gp is None:
                        gp = {p: SCORERS[p](last[4]) for p in objs}
                    ref = ref_props_per_seed[seed_idx]
                    props = {p: {"score": gp[p], "improved": gp[p] > ref[p]} for p in objs}
                    b["timesteps"][-1] = last[:5] + (props,) + last[6:]

    return beams_per_seed


def _beam_score(beam: dict) -> float:
    """Ranking score: cumulative log-prob + value of the latest state.

    Only scalars are read out here (.item()); the tensors inside `timesteps` stay attached
    to the graph for the training update.
    """
    if not beam["timesteps"]:
        return 0.0
    cum_logp = sum(float(s[0].item()) for s in beam["timesteps"])
    tail_value = float(beam["timesteps"][-1][1].item())
    return cum_logp + tail_value
