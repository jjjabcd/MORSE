"""
Dataset loading and run-directory helpers for the router.

The multi-objective datasets under `data/` are RePO's: each record carries an
`instruction` string (used verbatim as the prompt template — see `morse.router.state`)
plus `meta-data` with the seed molecule and the task's objective combination.
"""
import glob
import json
import os
from typing import List

from morse.router.reward import parse_objectives

# Short codes for the three objective combinations the dataset ships (each letter is
# the property's first letter: b=bbbp, d=drd2, p=plogp, q=qed). Every file name always
# starts with "bbbp" — the dataset only has 3-way combos that include bbbp — so bdp/bdq/bpq
# already disambiguate the drd2/plogp/qed part.
TASK_FILES = {
    "bdp": "IND_sft_train_data_bbbp+drd2+plogp.json",   # bbbp+drd2+plogp
    "bdq": "IND_sft_train_data_bbbp+drd2+qed.json",     # bbbp+drd2+qed
    "bpq": "IND_sft_train_data_bbbp+plogp+qed.json",    # bbbp+plogp+qed
}


def task_dataset_path(data_dir: str, task: str) -> str:
    """Resolve a task code (bdp/bdq/bpq) to its JSON file under `data_dir`."""
    if task not in TASK_FILES:
        raise ValueError(f"unknown task {task!r}; choose one of {sorted(TASK_FILES)}")
    return os.path.join(data_dir, TASK_FILES[task])


def load_dataset(paths: List[str]) -> List[dict]:
    """Load router episodes from one or more JSON files (or directories of them).

    Returns records of {source_smiles, objectives, instruction_template}. The
    instruction is kept exactly as the dataset wrote it; `state.substitute_smiles`
    later swaps the molecule inside its `<SMILES>` span.
    """
    files: List[str] = []
    for p in paths:
        if os.path.isdir(p):
            files.extend(sorted(glob.glob(os.path.join(p, "*.json"))))
        else:
            files.append(p)
    if not files:
        raise FileNotFoundError(f"no JSON files found under {paths}")

    records = []
    for path in files:
        with open(path) as fh:
            rows = json.load(fh)
        for row in rows:
            meta = row.get("meta-data", {})
            source = meta.get("source_smiles")
            task = meta.get("task")
            instruction = row.get("instruction")
            if not (source and task and instruction):
                continue     # skip malformed rows rather than failing a long run
            records.append({
                "source_smiles": source,
                "objectives": parse_objectives(task),
                "instruction_template": instruction,
            })
    if not records:
        raise ValueError(f"no usable records in {files}")
    return records


class EpochSampler:
    """Shuffle-without-replacement chunking over `dataset` — the deep-learning "epoch"
    notion, in place of the with-replacement `rng.choice` sampling `algo_ppo.py`'s
    `build_batch` used before: every record is drawn exactly once per epoch, not
    resampled at random each step (which could starve some records and over-sample
    others within any given stretch of steps).

    `next_chunk(n)` is the only entry point `build_batch` needs: hands back the
    next `n` records from the current shuffled order. No record is ever dropped:
    when fewer than `n` remain in the current epoch, `next_chunk` takes what's left,
    reshuffles a fresh epoch, and tops the chunk up from the start of that new
    order — so a chunk can straddle two epochs' shuffles, but every single record
    still gets used exactly once per true epoch (nothing skipped, nothing double
    counted within an epoch boundary).

    `state()`/`restore()` let `--resume` continue the exact same shuffle position
    instead of starting a fresh epoch — same rationale as `train_router`'s
    `rng_state`/`torch_rng_state` handling: reproducing the draw *sequence*, not just
    its statistics, is what resume promises. Uses its own `rng` (pass the same
    `random.Random` instance `train_router` already restores/persists elsewhere, so
    a single `rng_state` blob covers both). Shuffling is lazy (`order` starts empty,
    `pos` at 0) rather than done in `__init__`, so a freshly-constructed sampler that's
    about to be `restore()`d never wastes/desyncs an `rng` draw on a shuffle nobody
    asked for."""

    def __init__(self, dataset: List[dict], rng):
        self.dataset = dataset
        self.rng = rng
        self.order: List[int] = []
        self.pos = 0

    def next_chunk(self, n: int) -> List[dict]:
        if n > len(self.dataset):
            raise ValueError(f"chunk size {n} exceeds dataset size {len(self.dataset)}")
        idxs: List[int] = []
        while len(idxs) < n:
            take = self.order[self.pos:self.pos + (n - len(idxs))]
            idxs.extend(take)
            self.pos += len(take)
            if self.pos >= len(self.order):
                self.order = list(range(len(self.dataset)))
                self.rng.shuffle(self.order)
                self.pos = 0
        return [self.dataset[i] for i in idxs]

    def state(self) -> dict:
        return {"order": list(self.order), "pos": self.pos}

    def restore(self, state: dict) -> None:
        self.order = list(state["order"])
        self.pos = state["pos"]


def encoder_label(encoder_model: str) -> str:
    """Short, filesystem/wandb-safe label for an encoder id, e.g.
    'Qwen/Qwen2.5-7B-Instruct' -> 'Qwen2.5-7B-Instruct'. The org prefix is dropped
    because used raw it would inject an extra, unintended path level (`.../Qwen/
    Qwen2.5-7B-Instruct/...`) — a bare id with no '/' (already unusual) passes through
    unchanged."""
    return encoder_model.rsplit("/", 1)[-1]


def resolve_out_dir(task: str, llm: str, mode: str,
                    base: str = "outputs/router") -> str:
    """Training directory: `outputs/router/<task>/<llm>/<mode>`.

    `task`, `llm`, and `mode` already identify the objective combination, state
    encoder, and trajectory strategy. Run arguments are saved in `config.json` next
    to the outputs.
    """
    path = os.path.join(base, task, llm, mode)
    os.makedirs(path, exist_ok=True)
    return path


def resolve_eval_dir(task: str, llm: str, mode: str, eval_tag: str,
                     base: str = "outputs/router") -> str:
    """Eval-run directory, nested inside the training run it evaluates rather than a
    separate top-level tree: `outputs/router/<task>/<llm>/<mode>/eval/<eval_tag>`.
    The same `(task, llm, mode)` parent is used for training checkpoints/history and
    evaluation results.

    `eval_tag` distinguishes decoding mode within that one eval/ folder: "greedy",
    "sampled", or "sampled_T<temperature>"."""
    path = os.path.join(base, task, llm, mode, "eval", eval_tag)
    os.makedirs(path, exist_ok=True)
    return path


def save_config(out_dir: str, args) -> None:
    """Snapshot the run's arguments next to its outputs, so a results folder always
    says what produced it."""
    cfg = vars(args) if hasattr(args, "__dict__") else dict(args)
    with open(os.path.join(out_dir, "config.json"), "w") as fh:
        json.dump(cfg, fh, indent=2, sort_keys=True, default=str)


def save_history_csv(path: str, header: List[str], rows: List[tuple]) -> None:
    """Write the full training history as a CSV (rewritten each time — the caller is
    expected to hand in the complete row list, prior sessions included; see
    `load_history_csv` for reading a previous run's rows back in before a resume)."""
    import csv
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def load_history_csv(path: str) -> List[tuple]:
    """Read back a previously-written history CSV as (step, ...) tuples, or [] if it
    doesn't exist yet. Used on --resume so the merged file keeps every step's row
    across the interruption instead of only the rows produced after resuming."""
    if not os.path.exists(path):
        return []
    import csv
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    if not rows:
        return []
    return [tuple(row) for row in rows[1:]]   # drop the header row


def save_trajectories_jsonl(path: str, step_num: int, records) -> None:
    """Write one step's full timestep-by-timestep trajectories as pretty-printed
    JSON records, one per episode, separated by a blank line.

    `records` is `train_none.collect_trajectories`/`train_beam.collect_trajectories`'s
    flattened output:
    `[(timesteps, reward, sim, improvement, source_smiles, objectives, dense_rewards,
    obj_stats), ...]`, where each `timesteps` entry is `(logprob, value, action_name,
    smiles_before, smiles_after, properties, entropy)` — `properties` is `{prop:
    {"score": float, "improved": bool}, ...}`, one entry per objective this episode
    actually optimizes (this task's action space only has these, see
    `agent.task_action_names`). `dense_rewards[t]` (potential-based `r_t`, see
    `agent.rollout`'s docstring) is written per-timestep alongside `properties` — the
    intermediate-timestep view `--wandb`/`train_history.csv`'s per-step aggregates
    don't give you (they only see the episode's terminal `reward`, which is
    `sum(dense_rewards)` exactly). `obj_stats` (per-objective improved/delta) isn't
    written here — it's already covered by those same per-step aggregates, so a
    per-episode dump would just be the same information at wider grain.

    One file per step (`path` already encodes `step_num`, e.g.
    `trajectories/step_00042.jsonl`) rather than one growing file for the whole run,
    so a multi-hour run doesn't produce a single multi-GB file that's slow to open just
    to look at one step.

    Records are indented (`indent=2`) for on-disk readability, so despite the `.jsonl`
    filename this is NOT line-delimited JSON — each record spans multiple lines. Read
    it back with a streaming multi-object parser (e.g. `json.JSONDecoder().raw_decode`
    in a loop), not `for line in f: json.loads(line)`. This trades away plain JSONL's
    crash-safety (a killed process can only corrupt the one record it was mid-write on)
    and `tail -f`-friendliness for readability — deliberate, since these files are for
    a human to open and skim, not machine-streamed during a run.
    logp/value are read out as plain floats (`.item()`) — the autograd graph they carry
    during training has no meaning once serialized.
    """
    import json
    with open(path, "w") as fh:
        for i, (timesteps, reward, sim, improvement, source_smiles, objectives,
                dense_rewards, _obj_stats) in enumerate(records):
            row = {
                "step": step_num,
                "source_smiles": source_smiles,
                "objectives": objectives,
                "final_smiles": timesteps[-1][4] if timesteps else source_smiles,
                "reward": reward,
                "similarity": sim,
                "improvement": improvement,
                "timesteps": [
                    {
                        "timestep": t,
                        "action": action,
                        "smiles_before": before,
                        "smiles_after": after,
                        "properties": props,
                        "logp": float(logp.item()),
                        "value": float(value.item()),
                        "entropy": float(entropy.item()),
                        "dense_reward": dense_rewards[t],
                    }
                    for t, (logp, value, action, before, after, props, entropy)
                    in enumerate(timesteps)
                ],
            }
            if i:
                fh.write("\n")
            fh.write(json.dumps(row, indent=2, ensure_ascii=False) + "\n")
