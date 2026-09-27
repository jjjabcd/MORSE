"""
Multi-objective evaluation/generation for a trained router — merged: "generate" (roll
out a policy over arbitrary seeds) and "evaluate" (roll out over the seen/unseen test
splits and report RePO-comparable metrics) are the same rollout, just over a different
input and with/without a ground-truth summary — so this module does both instead of
duplicating the rollout+selection logic across two files (that duplication is exactly
how the beam-selection tie-break bug below existed in two places at once).

Metrics follow RePO's mumo_evaluate (and MO_AGENT's port of it), so router numbers are
comparable to the published multi-objective results:

  Success Rate  : fraction of molecules where EVERY requested objective improved
  Similarity    : mean Tanimoto to the seed (Morgan r2, 2048 bits)
  Per-property  : mean seed score, mean generated score, mean delta, improvement rate

--test_dir (default) evaluates every seen/unseen test file separately, since success
rate is not comparable across different objective sets. --input evaluates a single
router JSON dataset or seeds CSV instead (the old `agent.py generate` use case) --
still gets the same per-molecule detail CSV and summary CSV, just tagged by the input
filename instead of a (split, objectives) pair.

Run through root `evaluate.py` or a task-specific `scripts/*_eval.sh` wrapper.
"""
import argparse
import glob
import json
import os
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from morse.oracles.properties import similarity
from morse.router.agent import add_common_args, rollout, setup_runtime, task_action_names, _policy_device
from morse.router.state import SCORERS


def _split_of(path: str) -> str:
    """Test files are named ..._seen_... / ..._unseen_...; 'unseen' is checked first
    because 'seen' is a substring of it."""
    name = os.path.basename(path)
    return "unseen" if "unseen" in name else "seen"


def _load_input(path: str) -> List[dict]:
    """Read seeds from a router JSON dataset, or a CSV with smiles/objectives columns
    (in which case the instruction is synthesized, since a bare CSV carries none). Used
    by --input (arbitrary generation); --test_dir's files are always JSON and go
    through utils.load_dataset directly instead."""
    if path.endswith(".json"):
        from morse.router.utils import load_dataset
        return load_dataset([path])

    from morse.router.reward import parse_objectives
    df = pd.read_csv(path)
    smiles_col = "smiles" if "smiles" in df.columns else "source_smiles"
    records = []
    for _, row in df.iterrows():
        objectives = parse_objectives(str(row["objectives"]))
        smi = str(row[smiles_col])
        records.append({
            "source_smiles": smi,
            "objectives": objectives,
            "instruction_template": (
                "Alter the given molecule to meet the desired property changes with the "
                "least structural alteration possible.\n"
                f"Input : <SMILES> {smi} </SMILES>\n"
                f"Adjust: improve {', '.join(objectives)}"
            ),
        })
    return records


def evaluate_file(policy, encoder, editors, records: List[dict], reward_fn,
                  action_names: List[str], *,
                  max_timesteps: int, K: int, batch_size: int, device: str,
                  traj_strategy: str, beam_width: int,
                  editor_num_beams: int = 1, greedy: bool = True,
                  temperature: float = 1.0,
                  save_trajectory_path: str = None) -> pd.DataFrame:
    """Roll out every record (greedily by default) and score the result molecule by
    molecule.

    `greedy=False` (see `--sample`) draws each action from the policy's own
    `Categorical(logits=...)` instead of taking the argmax -- diagnostic only, not
    the default eval protocol (RePO-comparable numbers assume greedy). Motivation:
    greedy decoding always picks the single highest-logit action, so even a policy
    whose logits only weakly favor one action over the others (as opposed to a
    policy that has learned nothing at all, where the "favored" action is just
    whichever one numerical noise happens to edge out) reports as a 100%
    single-action distribution -- indistinguishable from true collapse without
    looking at the actual probabilities `--sample` exposes.

    `temperature` (see `--temperature`, only meaningful together with `--sample`)
    rescales the sampled-from distribution (`agent.rollout`'s own `temperature`
    param) without changing greedy's argmax at all -- <1 sharpens it back toward
    greedy, >1 flattens it toward uniform. Only 4 actions in this action space, so
    top-k/nucleus sampling (built for pruning a huge vocabulary) has nothing
    meaningful to prune; temperature is the only knob that actually does anything
    here. `traj_strategy="beam"` ignores both `greedy` and `temperature` (beam
    search has no per-step sampling step the way a single rollout does).

    `editor_num_beams` is threaded through to `rollout`/`beam_rollout` (and from there
    to `step_env`/the editors) so a policy trained with `--editor_num_beams>1`
    (v6/v7/v9) is evaluated with the same editor decode mode it was trained with,
    instead of always silently falling back to `num_beams=1` sampling regardless of
    what `--editor_num_beams` was passed on the command line -- a real gap this fixes,
    not a no-op default.

    Both branches below select their final molecule by `(reward, sim)`, matching
    `agent.step_env`/`train_beam.py::collect_trajectories`'s tie-break (see their
    docstrings): `reward` is hard-gated to exactly 0.0 below `min_similarity`
    regardless of the actual sim value, so most real candidate pools tie there, and an
    unbroken tie previously fell back silently to `cand`/`beams`'s own order (for the
    beam branch specifically, that's the beam-search pruning's policy-score order, not
    reward or similarity at all -- the same bug already fixed in `train_beam.py`).

    `save_trajectory_path`, if given, additionally writes one real JSONL line per
    record (`{seed_smiles, final_smiles, objectives, steps: [{t, action,
    smiles_before, smiles_after, similarity, properties}, ...]}`) -- unlike
    `train_none.py`'s `--save_trajectories` (`utils.save_trajectories_jsonl`,
    pretty-printed multi-line records keyed by training step), this is the
    intermediate-timestep molecules for an *eval* run over the seen/unseen test
    split, which nothing else persists (the detail CSV only keeps
    `seed_smiles`/`final_smiles`). Each step's `similarity` is that step's
    molecule's Tanimoto similarity to `seed_smiles` (not the editor's own candidate
    ranking similarity -- recomputed here, against the fixed seed, same as
    `reward_fn`'s own `sim` component); `properties` is `{objective: {"score":
    float, "improved": bool}, ...}` for this task's own objectives, from
    `rollout`/`beam_rollout`'s `score_properties=True` (only turned on when
    `save_trajectory_path` is set -- it costs real extra oracle calls otherwise).
    """
    rows = []
    traj_fh = open(save_trajectory_path, "w") if save_trajectory_path else None
    want_step_scores = traj_fh is not None

    for start in range(0, len(records), batch_size):
        batch = records[start:start + batch_size]

        if traj_strategy == "beam":
            from morse.router.beam import beam_rollout
            per_episode = beam_rollout(policy, encoder, editors, batch, action_names,
                                       reward_fn, beam_width=beam_width,
                                       max_timesteps=max_timesteps,
                                       K=K, device=device, editor_num_beams=editor_num_beams,
                                       score_properties=want_step_scores)
            finals, trajs = [], []
            for item, beams in zip(batch, per_episode):
                cand = [b["smiles"] for b in beams]
                rewards, sims, _imps = reward_fn(
                    cand, [item["source_smiles"]] * len(cand), item["objectives"],
                    return_components=True)
                best = int(max(range(len(cand)), key=lambda k: (rewards[k], sims[k])))
                finals.append(cand[best])
                trajs.append(beams[best]["timesteps"])
        else:
            with torch.no_grad():
                finals, trajs, _dense, _emb_cache = rollout(
                    policy, encoder, editors, batch, action_names, reward_fn,
                    max_timesteps=max_timesteps, K=K, greedy=greedy, device=device,
                    editor_num_beams=editor_num_beams, temperature=temperature,
                    score_properties=want_step_scores)

        # Warm the bbbp cache once for the whole batch (seeds + generated).
        objectives_here = set(o for item in batch for o in item["objectives"])
        if "bbbp" in objectives_here:
            from morse.router.state import bbbp_warm
            try:
                bbbp_warm(finals + [b["source_smiles"] for b in batch])
            except Exception:
                pass

        for i, item in enumerate(batch):
            seed_smi, gen_smi = item["source_smiles"], finals[i]
            objectives = item["objectives"]
            seed_props = {o: SCORERS[o](seed_smi) for o in objectives}
            gen_props = {o: SCORERS[o](gen_smi) for o in objectives}
            improved = {o: gen_props[o] > seed_props[o] for o in objectives}

            row = {
                "seed_smiles": seed_smi,
                "final_smiles": gen_smi,
                "objectives": "+".join(objectives),
                "similarity": round(float(similarity(seed_smi, gen_smi)), 4),
                "success": int(all(improved.values())),
                "n_timesteps": len(trajs[i]),
                "actions_taken": ">".join(s[2] for s in trajs[i]),
            }
            for o in objectives:
                row[f"seed_{o}"] = round(seed_props[o], 4)
                row[f"gen_{o}"] = round(gen_props[o], 4)
                row[f"delta_{o}"] = round(gen_props[o] - seed_props[o], 4)
                row[f"improved_{o}"] = int(improved[o])
            rows.append(row)

            if traj_fh is not None:
                steps = []
                for t, s in enumerate(trajs[i], start=1):
                    smiles_after, props = s[4], s[5]
                    steps.append({
                        "t": t, "action": s[2], "smiles_before": s[3], "smiles_after": smiles_after,
                        "similarity": round(float(similarity(seed_smi, smiles_after)), 4),
                        "properties": ({o: round(v["score"], 4) for o, v in props.items()}
                                      if props is not None else None),
                    })
                traj_fh.write(json.dumps({
                    "seed_smiles": seed_smi, "final_smiles": gen_smi,
                    "objectives": "+".join(objectives), "steps": steps,
                }) + "\n")

        print(f"    {min(start + batch_size, len(records))}/{len(records)}", flush=True)

    if traj_fh is not None:
        traj_fh.close()
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, objectives: List[str]) -> Dict[str, float]:
    summary = {
        "objectives": "+".join(objectives),
        "n": len(df),
        "success_rate": round(float(df["success"].mean()), 4) if len(df) else 0.0,
        "mean_similarity": round(float(df["similarity"].mean()), 4) if len(df) else 0.0,
        "mean_timesteps": round(float(df["n_timesteps"].mean()), 2) if len(df) else 0.0,
    }
    for o in objectives:
        summary[f"improved_rate_{o}"] = round(float(df[f"improved_{o}"].mean()), 4)
        summary[f"mean_delta_{o}"] = round(float(df[f"delta_{o}"].mean()), 4)
    return summary


def main():
    p = argparse.ArgumentParser(
        description="Evaluate a trained router on the seen/unseen multi-objective "
                    "splits (--test_dir, default), or generate over an arbitrary "
                    "router JSON dataset / seeds CSV (--input).")
    p.add_argument("--policy", required=True)
    src = p.add_mutually_exclusive_group()
    src.add_argument("--test_dir", default="data/TEST_multi_prop",
                     help="directory of seen/unseen test JSON files (default mode)")
    src.add_argument("--input", help="a single router JSON dataset or seeds CSV, "
                     "evaluated as one group instead of --test_dir's per-split ones")
    p.add_argument("--task", required=True, choices=["bdp", "bdq", "bpq"],
                   help=("which action space --policy was trained with (must match —"
                         "see agent.task_action_names). --test_dir files whose own "
                         "objectives don't match this task's are skipped (a policy's "
                         "action indices only mean something for the task it was "
                         "trained on because the action space is task-specific); "
                         "also labels the output path"))
    p.add_argument("--K", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--limit", type=int, default=0,
                   help="cap molecules per test file (0 = all); useful for a quick check")
    p.add_argument("--sample", action="store_true",
                   help="diagnostic only, not the default eval protocol: draw each "
                       "action from the policy's own distribution instead of taking "
                       "the argmax (greedy). Reveals whether an eval action "
                       "distribution that looks 100%% single-action under greedy is a "
                       "real collapse (policy assigns ~all probability to one action) "
                       "or just greedy amplifying a weak-but-real preference (policy "
                       "still puts meaningful probability on the others) -- see "
                       "evaluate_file's docstring. Writes to a separate "
                       "sampled output dir so it never overwrites the "
                       "regular greedy run's results.")
    p.add_argument("--temperature", type=float, default=1.0,
                   help="only used with --sample (ignored, with a warning, otherwise "
                       "-- greedy's argmax doesn't have a temperature). Rescales the "
                       "sampled-from distribution: <1 sharpens it back toward greedy, "
                       ">1 flattens it toward uniform. 4 actions total, so top-k/"
                       "nucleus sampling has nothing meaningful to prune here --  "
                       "temperature is the only real knob. Writes to "
                       "sampled_T<temperature> so different values never "
                       "overwrite each other or the plain --sample (T=1) run.")
    p.add_argument("--save_trajectories", action="store_true",
                   help="also write <tag>_trajectories.jsonl next to the detail CSV, "
                       "one line per molecule with every intermediate timestep's "
                       "smiles_before/smiles_after plus that step's similarity-to-seed "
                       "and per-objective property scores -- the detail CSV only keeps "
                       "seed_smiles/final_smiles, so without this flag eval never "
                       "persists what happened in between (unlike train_none.py's "
                       "own --save_trajectories, this is for the seen/unseen test "
                       "split, not training rollouts). Costs real extra oracle calls "
                       "(score_properties=True) on top of the run's normal cost.")
    add_common_args(p)
    args = p.parse_args()

    if args.temperature != 1.0 and not args.sample:
        print(f"[router-eval] WARNING: --temperature {args.temperature} has no effect "
             "without --sample (greedy's argmax ignores temperature) -- ignoring it.",
             flush=True)

    from morse.router.model import load_policy
    from morse.router.reward import MultiObjectiveReward
    from morse.router.utils import encoder_label, load_dataset, resolve_eval_dir, save_config

    eval_tag = "sampled" if args.sample else "greedy"
    if args.sample and args.temperature != 1.0:
        eval_tag += f"_T{args.temperature}"
    out_dir = resolve_eval_dir(args.task, encoder_label(args.encoder_model),
                               args.traj_strategy, eval_tag)
    save_config(out_dir, args)

    action_names = task_action_names(args.task)
    this_task_objectives = set(a for a in action_names if a != "stop")

    encoder, editors = setup_runtime(args)
    dev = _policy_device(args)
    policy = load_policy(args.policy, encoder.hidden_size, device=dev,
                         action_names=action_names)
    reward_fn = MultiObjectiveReward(min_similarity=args.min_similarity)

    # (path, tag, records) triples -- --input gives exactly one, --test_dir gives one
    # per seen/unseen file (objectives-mismatched files skipped, see docstring).
    jobs = []
    if args.input:
        records = _load_input(args.input)
        if args.limit:
            records = records[:args.limit]
        tag = os.path.splitext(os.path.basename(args.input))[0]
        jobs.append((args.input, tag, records))
    else:
        test_files = sorted(glob.glob(os.path.join(args.test_dir, "*.json")))
        if not test_files:
            raise FileNotFoundError(f"no test JSON under {args.test_dir}")
        for path in test_files:
            records = load_dataset([path])
            if args.limit:
                records = records[:args.limit]
            objectives = records[0]["objectives"]
            if set(objectives) != this_task_objectives:
                print(f"[router-eval] skipping {os.path.basename(path)}: objectives "
                     f"{objectives} don't match --task {args.task!r}'s "
                     f"{sorted(this_task_objectives)}", flush=True)
                continue
            tag = f"{_split_of(path)}_{'+'.join(objectives)}"
            jobs.append((path, tag, records))

    summaries = []
    for path, tag, records in jobs:
        print(f"[router-eval] {tag}: {len(records)} molecules", flush=True)

        traj_path = (os.path.join(out_dir, f"{tag}_trajectories.jsonl")
                    if args.save_trajectories else None)
        df = evaluate_file(policy, encoder, editors, records, reward_fn, action_names,
                           max_timesteps=args.max_timesteps, K=args.K,
                           batch_size=args.batch_size,
                           device=dev, traj_strategy=args.traj_strategy,
                           beam_width=args.beam_width,
                           editor_num_beams=args.editor_num_beams,
                           greedy=not args.sample, temperature=args.temperature,
                           save_trajectory_path=traj_path)
        df.to_csv(os.path.join(out_dir, f"{tag}_detail.csv"), index=False)

        objectives = records[0]["objectives"]
        summary = summarize(df, objectives)
        summary["tag"] = tag
        pd.DataFrame([summary]).to_csv(os.path.join(out_dir, f"{tag}_summary.csv"), index=False)
        summaries.append(summary)

        print(f"[router-eval] {tag}: success={summary['success_rate']:.4f} "
              f"sim={summary['mean_similarity']:.4f} timesteps={summary['mean_timesteps']:.2f}",
              flush=True)

    combined = os.path.join(out_dir, "summary_all.csv")
    pd.DataFrame(summaries).to_csv(combined, index=False)
    print(f"\n[router-eval] mean success_rate: "
          f"{np.mean([s['success_rate'] for s in summaries]):.4f}", flush=True)
    print(f"[router-eval] wrote {combined}", flush=True)


if __name__ == "__main__":
    main()
