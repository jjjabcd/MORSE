"""PPO — clipped surrogate objective, with a FIFO replay buffer across steps.

The router's only RL algorithm (REINFORCE and GRPO were removed — this module used
to be one of three interchangeable `--algorithm` choices `train_common.train_router`
picked between; now it's the only one, imported directly). Exposes exactly two
functions:

    build_batch(sampler, batch_episodes, **algo_kwargs) -> List[dict]
    update(policy, opt, flat, *, gamma, value_coef, grad_clip, entropy_coef,
           algo_state, **algo_kwargs) -> (loss_info: dict, new_algo_state)

`flat`'s rows are `(timesteps, reward, sim, improvement, source_smiles, objectives,
dense_rewards, obj_stats)` — `reward` is the terminal Φ(final molecule) (kept for
logging/best.pt selection); `dense_rewards` is the per-timestep potential-based reward
this episode's `timesteps` were assigned during rollout (`r_t = Φ(s_t) - Φ(s_{t-1})`,
see `agent.rollout`'s docstring) — `sum(dense_rewards) == reward` exactly
(telescoping). `timesteps` entries are `(logprob, value, action_name, smiles_before,
smiles_after, properties, entropy)`. `loss_info` always carries `"loss"` (the scalar
actually backpropped) and `"policy_loss"`/`"baseline_loss"`/`"entropy"` (what
`train_common` logs to wandb/train_history.csv) as plain floats. `algo_state` is the
FIFO replay buffer described below (opaque to `train_common`, threaded through
`--resume` via `fix_buffer_device`).

Textbook PPO is on-policy: it reuses *one* freshly-collected batch for `ppo_epochs`
minibatch updates, then discards it. The replay buffer here goes one step further and
also reuses *previous steps'* batches (FIFO, capped at `ppo_buffer_size` steps'
worth) — a deliberate deviation, not an oversight. The trade-off: the older an entry,
the more its collecting policy has diverged from the current one, so its
importance-sampling ratio `exp(new_logp - old_logp)` drifts further from 1 and gets
clipped harder — beyond a few steps old, an entry contributes almost no gradient at
all, just wasted forward-pass compute. That's why `ppo_buffer_size` defaults small
(a handful of steps, not hundreds): a big buffer doesn't add signal, it adds dead
weight.

`update()` requires `emb_cache` (from `collect_trajectories_fn(need_cache=True)`,
see `agent.rollout`'s docstring) — PPO re-runs `RouterPolicy`'s trunk+heads once per
`ppo_epochs` per buffered timestep, and doing that against raw text would mean
re-running the frozen 7B encoder every epoch, which dominates rollout cost and would
make multi-epoch updates far more expensive than a single-epoch update.

Returns (`dense_rewards` in `flat`) are folded into each buffered entry's
`returns`/`advantage` at collection time via a standard backward-discounted sum
(`G_t = r_t + gamma * G_{t+1}`, `advantage = G_t - V(s_t)`) — frozen there and never
recomputed later. Entropy is the one thing NOT frozen from rollout time: each
`ppo_epoch` recomputes it fresh from the *current* policy's logits (same reason
`new_logp` is recomputed fresh each epoch — an entropy bonus is supposed to push the
policy being optimized right now, not the one that collected the data).
"""
from typing import List, Optional

import torch
import torch.nn.functional as F

DEFAULT_PPO_EPOCHS = 4
DEFAULT_CLIP_EPS = 0.2
DEFAULT_PPO_BUFFER_SIZE = 3   # steps' worth of trajectories, not a raw trajectory count


def build_batch(sampler, batch_episodes: int, **_algo_kwargs) -> List[dict]:
    """Same as REINFORCE: one `EpochSampler` chunk. PPO's departure from on-policy
    REINFORCE is in `update`'s reuse of past batches, not in how a fresh batch is
    drawn."""
    return sampler.next_chunk(batch_episodes)


def fix_buffer_device(buffer: Optional[list]) -> Optional[list]:
    """Move every cached `emb`/`numeric`/`fp`/`descriptor` tensor in a resumed replay
    buffer back to CPU, in place. `agent.rollout`'s `emb_cache` entries are always
    `.detach().cpu()`'d at collection time (so a growing multi-step buffer doesn't
    quietly bloat GPU memory) -- but `train_none.py`/`train_beam.py`'s `--resume` loads
    the checkpoint with `torch.load(..., map_location=dev)`, which remaps *every*
    tensor in the checkpoint onto `dev`, this buffer included (same issue
    `train_router`'s `torch_rng_state` handling already works around, see its comment
    there). Call this on `ckpt.get("algo_state")` right after loading, before it reaches
    `train_router`. Without it, a buffer that survives across the resume boundary mixes
    cuda:N (remapped old entries) with cpu (freshly collected new entries) the next time
    `update()` tries to `torch.stack()` them together. No-op for `None`/an empty
    buffer, or one that's already on CPU. A pre-`--add_fp`/`--add_descriptor` buffer's
    entries have no `"fp"`/`"descriptor"` key at all (not just an empty one) --
    `.get()` skips those instead of KeyError-ing, since `update()` below only reads
    `"fp"`/`"descriptor"` when the *current* policy has `add_fp=True`/
    `add_descriptor=True`, at which point a resumed buffer without it would already
    have failed the checkpoint's own `detect_addons` shape check before getting here."""
    if not buffer:
        return buffer
    for entry in buffer:
        for step_cache in entry["cache"]:
            step_cache["emb"] = step_cache["emb"].cpu()
            step_cache["numeric"] = step_cache["numeric"].cpu()
            if "fp" in step_cache:
                step_cache["fp"] = step_cache["fp"].cpu()
            if "descriptor" in step_cache:
                step_cache["descriptor"] = step_cache["descriptor"].cpu()
    return buffer


def _buffer_entry(timesteps, cache_ep: List[dict], dense_rewards: List[float],
                  gamma: float) -> dict:
    """One episode, frozen at collection time: cached (emb, numeric, fp, descriptor,
    action_idx) per timestep plus the logp/value the *collecting* policy produced for it — these never
    change on later reuse, only `new_logp`/`new_value`/entropy (recomputed each
    ppo_epoch from the current policy) do. `returns`/`advantage` are computed once,
    here, from the collecting policy's own value estimate and this episode's dense
    reward stream — not recomputed from a later, moving value function, which is what
    keeps the clipped-surrogate objective well-defined across epochs."""
    T = len(timesteps)
    old_logp = [float(t[0].item()) for t in timesteps]
    old_value = [float(t[1].item()) for t in timesteps]
    G = 0.0
    returns = [0.0] * T
    for t in reversed(range(T)):
        G = dense_rewards[t] + gamma * G
        returns[t] = G
    advantage = [g - v for g, v in zip(returns, old_value)]
    return {"cache": cache_ep, "old_logp": old_logp, "returns": returns,
           "advantage": advantage, "T": T}


def update(policy, opt, flat, *, gamma: float, value_coef: float, grad_clip: float,
          entropy_coef: float = 0.0, algo_state: Optional[list] = None,
          emb_cache: Optional[list] = None, ppo_epochs: int = DEFAULT_PPO_EPOCHS,
          clip_eps: float = DEFAULT_CLIP_EPS,
          ppo_buffer_size: int = DEFAULT_PPO_BUFFER_SIZE, **_algo_kwargs):
    if emb_cache is None:
        raise ValueError(
            "algo_ppo.update requires collect_trajectories_fn(need_cache=True) -- "
            "train_common.train_router should always pass this")

    buffer: list = list(algo_state) if algo_state else []
    for (timesteps, _reward, _sim, _imp, _src, _objs, dense_rewards, _ostat), cache_ep in zip(flat, emb_cache):
        if not timesteps:
            continue
        buffer.append(_buffer_entry(timesteps, cache_ep, dense_rewards, gamma))

    # FIFO cap in units of "steps' worth" (this step's batch size), not a raw trajectory
    # count -- so ppo_buffer_size=3 means "the last ~3 steps of data", regardless of how
    # batch_episodes is configured.
    max_size = max(ppo_buffer_size, 1) * max(len(flat), 1)
    if len(buffer) > max_size:
        buffer = buffer[-max_size:]

    dev = next(policy.parameters()).device
    loss_sum = policy_loss_sum = baseline_loss_sum = entropy_sum = 0.0

    for _epoch in range(ppo_epochs):
        embs, numerics, fps, descriptors, action_idx = [], [], [], [], []
        old_logps, returns_flat, advantages_flat = [], [], []
        for entry in buffer:
            for t, step_cache in enumerate(entry["cache"]):
                embs.append(step_cache["emb"])
                numerics.append(step_cache["numeric"])
                fps.append(step_cache["fp"])
                descriptors.append(step_cache["descriptor"])
                action_idx.append(step_cache["action_idx"])
                old_logps.append(entry["old_logp"][t])
                returns_flat.append(entry["returns"][t])
                advantages_flat.append(entry["advantage"][t])

        emb_t = torch.stack(embs).to(dev)
        numeric_t = torch.stack(numerics).to(dev)
        fp_t = torch.stack(fps).to(dev)
        descriptor_t = torch.stack(descriptors).to(dev)
        action_t = torch.tensor(action_idx, dtype=torch.long, device=dev)
        old_logp_t = torch.tensor(old_logps, dtype=torch.float32, device=dev)
        returns_t = torch.tensor(returns_flat, dtype=torch.float32, device=dev)
        adv_t = torch.tensor(advantages_flat, dtype=torch.float32, device=dev)

        logits, values = policy(emb_t, numeric=numeric_t, fp=fp_t, descriptor=descriptor_t)
        new_logp = F.log_softmax(logits, dim=-1).gather(1, action_t.unsqueeze(1)).squeeze(1)
        mean_entropy = torch.distributions.Categorical(logits=logits).entropy().mean()

        ratio = torch.exp(new_logp - old_logp_t)
        surr1 = ratio * adv_t
        surr2 = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv_t
        policy_loss = -torch.min(surr1, surr2).mean()
        baseline_loss = F.mse_loss(values, returns_t)
        loss = policy_loss + value_coef * baseline_loss - entropy_coef * mean_entropy

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), grad_clip)
        opt.step()

        loss_sum += float(loss.item())
        policy_loss_sum += float(policy_loss.item())
        baseline_loss_sum += float(baseline_loss.item())
        entropy_sum += float(mean_entropy.item())

    loss_info = {
        "loss": loss_sum / ppo_epochs,
        "policy_loss": policy_loss_sum / ppo_epochs,
        "baseline_loss": baseline_loss_sum / ppo_epochs,
        "entropy": entropy_sum / ppo_epochs,
    }
    return loss_info, buffer
