"""
Multi-objective terminal reward for the router — the RePO MuMo formula.

.. math::

    \\text{reward}(g, r) =
    \\begin{cases}
        0 & \\text{if } g = r \\text{ (exact no-op) or } \\mathrm{sim}(g, r) < \\delta \\\\
        0.5 \\cdot \\mathrm{sim}(g, r)
        + 0.5 \\cdot \\frac{1}{|\\mathcal{P}|}
          \\sum_{p \\in \\mathcal{P}} \\mathbf{1}[g_p > r_p]
        & \\text{otherwise}
    \\end{cases}

- :math:`g` — the molecule the router ended the episode on
- :math:`r` — the seed (source) molecule the episode started from
- :math:`\\mathcal{P}` — this task's objectives (subset of qed/drd2/plogp/bbbp)
- :math:`\\delta` — minimum Tanimoto similarity; below it the reward is 0

The :math:`g = r` gate is not part of RePO's original formula — without it, an episode
that ends on the exact starting molecule (e.g. the router picks STOP before any edit)
scores a "free" 0.5 (:math:`\\mathrm{sim}=1`, no objective improved), which a real, risky
edit often can't beat, biasing the policy toward always stopping immediately.

Ported from MO_AGENT's `src/planner/reward.py`, with property lookups pointed at
`morse.oracles` local scorers instead of external HTTP property servers —
morse already scores all four properties in-process (or, for bbbp, via its own managed
subprocess), so the extra service tier would be redundant.

`min_similarity` defaults to 0.4 rather than RePO's 0.5, matching the similarity gate
the morse editors themselves were trained and evaluated against (COMA Eq. 8).
"""
from typing import Dict, List, Optional

from rdkit import Chem, RDLogger

from morse.oracles.properties import similarity
from morse.router.state import SCORERS

RDLogger.DisableLog("rdApp.*")

# Properties that may appear as optimization objectives.
MO_OBJECTIVES = ["bbbp", "drd2", "qed", "plogp"]

_OBJECTIVE_ALIASES = {
    "qed": "qed", "QED": "qed",
    "plogp": "plogp", "plogP": "plogp", "PLOGP": "plogp", "logp": "plogp",
    "drd2": "drd2", "DRD2": "drd2",
    "bbbp": "bbbp", "BBBP": "bbbp",
}


def canonicalize_objective(name: str) -> str:
    key = name.strip()
    if key in _OBJECTIVE_ALIASES:
        return _OBJECTIVE_ALIASES[key]
    raise ValueError(f"Unknown objective {name!r}. Available: {', '.join(MO_OBJECTIVES)}")


def parse_objectives(objectives) -> List[str]:
    """Accept "bbbp+drd2+qed", "bbbp,drd2,qed", or a list of any of those, and return a
    canonical list. The dataset names tasks with '+', hence both separators."""
    if isinstance(objectives, str):
        objectives = [objectives]
    parsed = []
    for item in objectives:
        for name in str(item).replace("+", ",").split(","):
            name = name.strip()
            if name:
                parsed.append(canonicalize_objective(name))
    if not parsed:
        raise ValueError("At least one objective must be provided.")
    return parsed


def compute_mo_improvement(gen_props: Dict[str, float], ref_props: Dict[str, float],
                           objectives: List[str]) -> float:
    """Fraction of objectives where the generated molecule beats the reference, in [0, 1]."""
    improved = sum(1 for p in objectives if gen_props.get(p, 0.0) > ref_props.get(p, 0.0))
    return improved / len(objectives)


class MultiObjectiveReward:
    """RePO MuMo reward: similarity-gated, then half structure + half objective progress.

    Args:
        min_similarity: Tanimoto gate. Below it the reward is 0 regardless of how much
            the properties improved — this is what stops the router from "improving"
            a molecule by walking away from the seed entirely.
    """

    def __init__(self, min_similarity: float = 0.4):
        self.min_similarity = min_similarity

    def __call__(self, smiles_list: List[str], ref_smiles_list: List[str],
                 objectives: List[str], ref_props_list: Optional[List[dict]] = None,
                 return_components: bool = False, return_objective_stats: bool = False,
                 return_gen_props: bool = False):
        """Score a batch of (generated, reference) pairs against a shared objective set.

        `ref_props_list` lets the caller pass pre-computed seed properties (the seeds
        repeat across episodes, and re-scoring them costs oracle calls).

        `return_objective_stats` adds a 4th return value — one
        `{objective: {"improved": bool, "delta": float}}` dict per molecule — read
        straight off the `gen_props`/`ref_props` this call already computes for the
        aggregate `improvement` fraction, so it costs no extra oracle calls. A molecule
        that never reached the per-objective scoring (invalid SMILES, or gated out by
        `min_similarity`) reports every objective as not-improved with delta 0.0, same
        as it contributes 0 to the aggregate `improvement` in that case.

        `return_gen_props` adds one more return value — the raw `gen_props`
        (`{objective: value}`) this call already computed per molecule, appended as the
        last element regardless of which other flags are set. Also free (same reason as
        `return_objective_stats`): lets a caller like `beam.beam_rollout` reuse these
        instead of a second oracle pass to fill in `--save_trajectories`' `properties`
        field. `None` for a molecule that never reached per-objective scoring (invalid
        SMILES or gated out by `min_similarity`), same cases as `zero_stats` above.
        """
        assert len(smiles_list) == len(ref_smiles_list), (
            f"length mismatch: {len(smiles_list)} vs {len(ref_smiles_list)}")
        objectives = parse_objectives(objectives)
        zero_stats = {o: {"improved": False, "delta": 0.0} for o in objectives}

        # Warm the bbbp cache for every molecule we are about to score, so the
        # per-molecule loop below does not make one subprocess round-trip each.
        if "bbbp" in objectives:
            from morse.router.state import bbbp_warm
            try:
                bbbp_warm([s for s in smiles_list + ref_smiles_list if s])
            except Exception:
                pass   # scoring falls back to per-molecule calls below

        rewards, sims, improvements, obj_stats, gen_props_list = [], [], [], [], []
        for i, (gen_smi, ref_smi) in enumerate(zip(smiles_list, ref_smiles_list)):
            if not gen_smi or Chem.MolFromSmiles(gen_smi) is None:
                rewards.append(0.0); sims.append(0.0); improvements.append(0.0)
                obj_stats.append(zero_stats); gen_props_list.append(None)
                continue

            sim = float(similarity(ref_smi, gen_smi))
            if sim < self.min_similarity:
                rewards.append(0.0); sims.append(sim); improvements.append(0.0)
                obj_stats.append(zero_stats); gen_props_list.append(None)
                continue

            gen_props = {o: SCORERS[o](gen_smi) for o in objectives}
            pre_ref = ref_props_list[i] if ref_props_list is not None else None
            if pre_ref is not None and all(o in pre_ref for o in objectives):
                ref_props = pre_ref
            else:
                ref_props = {o: SCORERS[o](ref_smi) for o in objectives}

            improvement = compute_mo_improvement(gen_props, ref_props, objectives)
            # An exact no-op (e.g. STOP picked before any edit, smiles_after == smiles_before)
            # would otherwise score a free 0.5*sim=0.5 despite improving nothing -- a safe
            # baseline that risky real edits often fail to beat, collapsing the policy onto
            # always stopping immediately. sim/improvement/obj_stats below stay the real
            # computed values regardless, so trajectory logs still show accurate diagnostics.
            reward = 0.0 if gen_smi == ref_smi else 0.5 * sim + 0.5 * improvement
            rewards.append(reward)
            sims.append(sim)
            improvements.append(improvement)
            obj_stats.append({
                o: {"improved": gen_props[o] > ref_props[o],
                   "delta": gen_props[o] - ref_props[o]}
                for o in objectives
            })
            gen_props_list.append(gen_props)

        result = rewards
        if return_objective_stats:
            result = (rewards, sims, improvements, obj_stats)
        elif return_components:
            result = (rewards, sims, improvements)
        if return_gen_props:
            if not isinstance(result, tuple):
                result = (result,)
            result = result + (gen_props_list,)
        return result
