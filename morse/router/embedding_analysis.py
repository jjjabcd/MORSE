"""Multi-GPU helpers for `notebook/analysis/state_embedding_compute.ipynb`.

Not used anywhere in the training/eval path -- this is analysis-only tooling for
visualizing the router's state embedding (`morse.router.model.LLMStateEncoder`'s
pooled output, see `morse.router.state.build_state`) across train/IND/OOD splits and
across timestep, via PCA/UMAP.

A `torch.cuda` context can't be shared across processes, so scaling embedding
computation across multiple GPUs means each worker process loads its own full copy
of whatever it needs (encoder, and for rollout also the editors + policy) on its
assigned device -- there is no cheaper way to parallelize this across GPUs. Workers
are plain top-level functions (not closures/notebook-local functions) specifically so
`multiprocessing`'s `spawn` start method (required for CUDA) can pickle and re-import
them in the child process.
"""
import multiprocessing as mp
from typing import Dict, List, Sequence, Tuple

import numpy as np


def _shard(items: Sequence, n: int) -> List[list]:
    """Split `items` into `n` contiguous chunks, as evenly as possible (the last
    chunks absorb the remainder) -- order within/across chunks is preserved so
    concatenating the workers' results back together reproduces the original order."""
    n = max(1, min(n, len(items)))
    base, extra = divmod(len(items), n)
    chunks, start = [], 0
    for i in range(n):
        size = base + (1 if i < extra else 0)
        chunks.append(list(items[start:start + size]))
        start += size
    return [c for c in chunks if c]


def _embed_texts_worker(args) -> np.ndarray:
    texts, device, encoder_model, llm_cache_dir, max_length, batch_size = args
    import torch

    from morse.router.model import LLMStateEncoder

    encoder = LLMStateEncoder(encoder_model, device=device, max_length=max_length,
                              cache_dir=llm_cache_dir)
    embs = []
    for i in range(0, len(texts), batch_size):
        with torch.no_grad():
            e = encoder.encode(texts[i:i + batch_size])
        embs.append(e.cpu().float().numpy())
    return np.concatenate(embs, axis=0) if embs else np.zeros((0, encoder.hidden_size))


def embed_texts_multi(texts: List[str], gpu_list: List[str], *,
                      encoder_model: str = "Qwen/Qwen2.5-7B-Instruct",
                      llm_cache_dir: str = "../../ckpts/llm", max_length: int = 256,
                      batch_size: int = 32) -> np.ndarray:
    """Embed `texts` (already-rendered `build_state` prompt strings), sharded evenly
    across `gpu_list` (e.g. `["cuda:0", "cuda:1"]`). One `LLMStateEncoder` is loaded
    per GPU (in its own worker process), each embeds its own shard, and the results
    are concatenated back in the original order. `len(gpu_list) == 1` runs in-process
    (no multiprocessing overhead for the common single-GPU case)."""
    if not texts:
        return np.zeros((0, 0))
    if len(gpu_list) == 1:
        return _embed_texts_worker((texts, gpu_list[0], encoder_model, llm_cache_dir,
                                    max_length, batch_size))

    chunks = _shard(texts, len(gpu_list))
    devices = gpu_list[:len(chunks)]
    ctx = mp.get_context("spawn")
    with ctx.Pool(len(chunks)) as pool:
        results = pool.map(_embed_texts_worker,
                           [(c, d, encoder_model, llm_cache_dir, max_length, batch_size)
                            for c, d in zip(chunks, devices)])
    return np.concatenate(results, axis=0)


def _rollout_worker(args) -> Tuple[np.ndarray, np.ndarray]:
    (records_shard, device, task, objectives, policy_path, checkpoints, encoder_model,
     llm_cache_dir, max_length, k, min_similarity, max_timesteps, batch_size,
     rollout_batch_size) = args
    import torch

    from morse.router.agent import build_editors, rollout, task_action_names
    from morse.router.model import LLMStateEncoder, load_policy
    from morse.router.reward import MultiObjectiveReward
    from morse.router.state import RouterState, bbbp_warm, build_state, set_bbbp_device

    # Without this, the bbbp scorer's out-of-process service defaults to an
    # unpinned GPU (effectively GPU0) regardless of which device this worker's own
    # encoder/editors/policy are on -- with multiple workers on different GPUs, that
    # piles every worker's bbbp service onto the same one GPU instead of spreading
    # them out, which is exactly what caused a real OOM here (encoder + 3 editors +
    # policy alone already use ~21/24 GiB on one card, leaving no room for extra
    # stray bbbp instances).
    set_bbbp_device(device)

    encoder = LLMStateEncoder(encoder_model, device=device, max_length=max_length,
                              cache_dir=llm_cache_dir)
    action_names = task_action_names(task)
    editor_actions = [a for a in action_names if a != "stop"]
    editors = build_editors(checkpoints, {a: device for a in editor_actions}, editor_actions)
    policy = load_policy(policy_path, encoder.hidden_size, device=device,
                         action_names=action_names)
    reward_fn = MultiObjectiveReward(min_similarity=min_similarity)

    # rollout() advances its whole `batch` in lockstep -- every active episode's
    # encoder/policy forward pass AND every episode's K-candidate editor generation
    # happen concurrently within one timestep. With the encoder + 3 editors + policy
    # alone already at ~21/24 GiB on one card (see set_bbbp_device comment above),
    # handing it this worker's entire shard (hundreds of molecules) as one `batch`
    # left no headroom and OOM'd. Chunking to `rollout_batch_size` (matches the
    # training batch size, a value already proven to fit) keeps the in-lockstep batch
    # the same size real training runs use.
    all_records = [{"instruction_template": r["instruction"],
                    "source_smiles": r["meta-data"]["source_smiles"],
                    "objectives": objectives} for r in records_shard]
    trajectories = []
    for i in range(0, len(all_records), rollout_batch_size):
        chunk = all_records[i:i + rollout_batch_size]
        _final, chunk_traj, _dense, _cache = rollout(
            policy, encoder, editors, chunk, action_names, reward_fn,
            max_timesteps=max_timesteps, K=k, greedy=True, device=device)
        trajectories += chunk_traj
    batch = all_records

    # Batch-warm the bbbp cache before re-rendering states for the embedding text --
    # without it, build_state's per-row SCORERS["bbbp"] call round-trips the
    # out-of-process scorer once per (molecule, timestep) pair instead of once for
    # the whole shard.
    try:
        bbbp_warm([t_step[3] for traj in trajectories for t_step in traj])
    except Exception:
        pass

    rows = []
    for item, traj in zip(batch, trajectories):
        for t_idx, t_step in enumerate(traj):
            smiles_before = t_step[3]
            state = RouterState(item["instruction_template"], smiles_before,
                                objectives, t_idx, max_timesteps)
            text, _ = build_state(state)
            rows.append((text, t_idx))
    texts = [r[0] for r in rows]
    ts = np.array([r[1] for r in rows])

    embs = []
    for i in range(0, len(texts), batch_size):
        with torch.no_grad():
            e = encoder.encode(texts[i:i + batch_size])
        embs.append(e.cpu().float().numpy())
    emb = np.concatenate(embs, axis=0) if embs else np.zeros((0, encoder.hidden_size))
    return emb, ts


def rollout_embed_multi(records: List[dict], gpu_list: List[str], *, task: str,
                        objectives: List[str], policy_path: str,
                        checkpoints: str = "../../ckpts/editor",
                        encoder_model: str = "Qwen/Qwen2.5-7B-Instruct",
                        llm_cache_dir: str = "../../ckpts/llm", max_length: int = 256,
                        k: int = 20, min_similarity: float = 0.4,
                        max_timesteps: int = 10, batch_size: int = 16,
                        rollout_batch_size: int = 32) -> Tuple[np.ndarray, np.ndarray]:
    """Greedy-rollout `records` (each a dataset row with `instruction`/
    `meta-data.source_smiles`) and embed every timestep's state, sharded across
    `gpu_list`. Each worker loads its own encoder + editors + policy (a full,
    independent copy per GPU -- CUDA contexts don't share across processes) and
    rolls out its shard of molecules to completion, `rollout_batch_size` molecules
    in lockstep at a time (default matches the training `batch_episodes` setting -- a
    value already proven to fit alongside the encoder + 3 editors + policy on one card;
    handing a worker's whole
    multi-hundred-molecule shard to `rollout()` in one lockstep batch OOMs). Returns
    `(embeddings, t_array)` concatenated back across workers in the original record
    order.

    This is the expensive half of `state_embedding_compute.ipynb` -- unlike
    `embed_texts_multi`, every timestep does a real editor call (`k` candidates
    scored each), not just a single encoder forward pass."""
    if not records:
        return np.zeros((0, 0)), np.zeros((0,), dtype=int)

    common = (task, objectives, policy_path, checkpoints, encoder_model, llm_cache_dir,
             max_length, k, min_similarity, max_timesteps, batch_size, rollout_batch_size)
    if len(gpu_list) == 1:
        return _rollout_worker((records, gpu_list[0], *common))

    chunks = _shard(records, len(gpu_list))
    devices = gpu_list[:len(chunks)]
    ctx = mp.get_context("spawn")
    with ctx.Pool(len(chunks)) as pool:
        results = pool.map(_rollout_worker, [(c, d, *common) for c, d in zip(chunks, devices)])
    embs = np.concatenate([r[0] for r in results], axis=0)
    ts = np.concatenate([r[1] for r in results], axis=0)
    return embs, ts
