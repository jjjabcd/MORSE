"""
Router state: the (instruction, current molecule) pair rendered into the text the
Qwen encoder embeds. Lipinski/property-score context reaches the policy exclusively
through this text (`RouterPolicy` has no separate numeric input) — `build_state` still
returns a parallel numeric vector alongside the text, but that's for
notebook/debugging inspection only; nothing in the training/rollout path consumes it.

The instruction is the dataset's own `instruction` string, used verbatim. It already
contains a `<SMILES> ... </SMILES>` span holding the seed molecule, so each timestep just
substitutes the current molecule into that span (a no-op at t=0) and appends the
Lipinski / objective-score context.

Property scores come from the shared local scorers (`morse.oracles`), so the
router scores molecules with exactly the functions the editors were trained against.
qed / penalized_logp are pure RDKit and drd2 is a local sklearn SVM; only bbbp drives
an out-of-process service.
"""
import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdFingerprintGenerator

from morse.oracles.properties import qed, penalized_logp

RDLogger.DisableLog("rdApp.*")

# Fixed order for the numeric vector `build_state` returns alongside the prompt text.
# Debugging/notebook use only — RouterPolicy does not consume this vector; the same
# values reach it exclusively via the prompt text (CONTEXT_SUFFIX below).
NUMERIC_FEATURES = ["mw", "logp", "hbd", "hba", "qed", "drd2", "plogp", "bbbp"]
NUMERIC_DIM = len(NUMERIC_FEATURES)

# All four scoreable properties, in the order used by the numeric vector's tail. Every
# state carries all of them, whether or not they are objectives of the current task —
# a property the task does not optimize is still information about the molecule (e.g.
# a drd2 edit that quietly wrecks qed).
PROPERTY_ORDER = ["qed", "drd2", "plogp", "bbbp"]

_SMILES_TAG_RE = re.compile(r"<SMILES>\s*(.*?)\s*</SMILES>", re.DOTALL)


def substitute_smiles(instruction_template: str, smiles: str) -> str:
    """Swap the molecule inside the instruction's `<SMILES> ... </SMILES>` span.

    The dataset instructions contain TWO such spans: an empty one in the boilerplate
    ("Output only the adjusted molecule ... using <SMILES> </SMILES> tags") and the one
    on the `Input :` line that actually holds the molecule. Only the non-empty span is
    replaced — substituting the first match blindly would rewrite the boilerplate and
    leave the real molecule frozen at the seed for the whole episode.

    At t=0 the span already holds the seed, so this is a no-op; from t=1 on it carries
    the edited molecule forward.
    """
    replaced = False

    def _sub(match):
        nonlocal replaced
        if replaced or not match.group(1).strip():
            return match.group(0)          # keep empty boilerplate spans untouched
        replaced = True
        return f"<SMILES> {smiles} </SMILES>"

    return _SMILES_TAG_RE.sub(_sub, instruction_template)


@dataclass
class Lipinski5:
    """The four Rule-of-Five descriptors themselves. The violation count is deliberately
    not included — it is a thresholded summary of these same four numbers, so it adds no
    information the policy cannot derive, while discarding the magnitudes."""
    mw: float
    logp: float
    hbd: int
    hba: int


def compute_lipinski(smiles: str) -> Lipinski5:
    """Rule-of-Five descriptors. All zeros for an unparseable SMILES, matching the
    reference oracles' convention of returning a sentinel rather than raising."""
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return Lipinski5(0.0, 0.0, 0, 0)
    try:
        return Lipinski5(float(Descriptors.MolWt(mol)),
                         float(Crippen.MolLogP(mol)),
                         int(Lipinski.NumHDonors(mol)),
                         int(Lipinski.NumHAcceptors(mol)))
    except Exception:
        return Lipinski5(0.0, 0.0, 0, 0)


# --------------------------------------------------------------------------- #
# ECFP4 fingerprint -- custom addition, not part of the ported COMA/RePO state
# representation (see `model.RouterPolicy`'s `add_fp` for why: the embedding-space
# embedding analysis found the encoder's pooled state is dominated by which
# instruction phrasing a record uses, not the molecule's own
# structure -- concatenating an explicit structural fingerprint gives the policy a
# signal that doesn't have to survive that instruction-dominated bottleneck).
# --------------------------------------------------------------------------- #
FP_DIM = 2048
FP_RADIUS = 2   # radius 2 = ECFP4 (diameter 4) by the usual ECFP naming convention
_MORGAN_GENERATOR = rdFingerprintGenerator.GetMorganGenerator(radius=FP_RADIUS, fpSize=FP_DIM)


def compute_fingerprint(smiles: str) -> List[float]:
    """ECFP4 (Morgan, radius=2) fingerprint as a length-`FP_DIM` 0/1 float list. All
    zeros for an unparseable SMILES, matching `compute_lipinski`'s sentinel
    convention (a zero vector is indistinguishable from "no structural signal", which
    is the honest answer when there's no valid molecule to fingerprint)."""
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return [0.0] * FP_DIM
    try:
        bits = _MORGAN_GENERATOR.GetFingerprintAsNumPy(mol)
        return [float(b) for b in bits]
    except Exception:
        return [0.0] * FP_DIM


# --------------------------------------------------------------------------- #
# ADMET-AI descriptor row -- custom addition, not part of the ported COMA/RePO state
# representation (see `model.RouterPolicy`'s `add_descriptor` for why: same
# instruction-dominated-embedding motivation as `compute_fingerprint` above, but a
# pharmacological read on the molecule rather than a structural one). Routed through
# `morse.oracles.bbbp` because it is the same ADMET-AI service call the
# `bbbp` objective score already makes every timestep -- `bbbp_warm` above already
# warms this cache too, so this rarely triggers its own subprocess round-trip.
# --------------------------------------------------------------------------- #
def compute_descriptor(smiles: str) -> List[float]:
    """Full ADMET-AI predicted-property row (`model.DESCRIPTOR_DIM`=52 floats: 8
    physicochemical + 3 medicinal-chemistry alerts + 41 predicted ADMET/tox
    endpoints) for `smiles`. All zeros for an unparseable/empty SMILES, matching
    `compute_lipinski`/`compute_fingerprint`'s sentinel convention. Column order
    comes from the live ADMET-AI service (`morse.oracles.bbbp.
    descriptor_names()`), not hardcoded here."""
    from morse.oracles.bbbp import descriptor as _descriptor
    return [float(v) for v in _descriptor(smiles, cuda_device=_BBBP_DEVICE)]


# --------------------------------------------------------------------------- #
# Property scorers. drd2/bbbp are imported lazily: drd2 needs a 35 MB pickle and
# bbbp spawns an ADMET-AI subprocess, and neither should be paid for by a caller
# whose task does not include that objective.
# --------------------------------------------------------------------------- #
_BBBP_DEVICE: Optional[str] = None


def set_bbbp_device(cuda_device: Optional[str]) -> None:
    """Pin the BBBP scorer service to a GPU (e.g. "cuda:2"). Must be called before
    the first bbbp() call — the service is a long-lived subprocess and keeps whatever
    device it started with."""
    global _BBBP_DEVICE
    _BBBP_DEVICE = cuda_device


def _score_drd2(smiles: str) -> float:
    from morse.oracles.drd2 import drd2
    return float(drd2(smiles))


def _score_bbbp(smiles: str) -> float:
    from morse.oracles.bbbp import bbbp
    return float(bbbp(smiles, cuda_device=_BBBP_DEVICE))


def bbbp_warm(smiles_list: List[str]) -> None:
    """Warm the BBBP cache for a batch in one round-trip. The per-molecule scorer is
    cached, so scoring a batch this way then reading it back one at a time costs a
    single subprocess call instead of len(smiles_list). Also warms the descriptor
    cache `compute_descriptor` reads (see its docstring) -- same underlying service
    call, no extra cost."""
    from morse.oracles.bbbp import bbbp_batch
    bbbp_batch(smiles_list, cuda_device=_BBBP_DEVICE)


SCORERS = {
    "qed": lambda s: float(qed(s)),
    "plogp": lambda s: float(penalized_logp(s)),
    "drd2": _score_drd2,
    "bbbp": _score_bbbp,
}


@dataclass
class RouterState:
    instruction_template: str   # dataset `instruction`, verbatim, fixed for the episode
    cur_smiles: str
    objectives: List[str]       # this task's subset, e.g. ["bbbp", "drd2", "qed"]
    timestep: int
    max_timesteps: int


def build_state(state: RouterState) -> Tuple[str, List[float]]:
    """Render the state to (prompt text, numeric feature vector).

    Both outputs are produced together because they share the Lipinski computation and
    the oracle calls, which are the expensive part (bbbp especially). The text always
    reaches `RouterPolicy` (via the encoder); the numeric vector additionally reaches it
    too under `--policy_arch original` (concatenated with the embedding — see
    `model.RouterPolicy.forward`), but is ignored entirely under `--policy_arch
    no_numeric`, where the text is the *only* channel these values reach the policy
    through.

    The prompt text's "Objective scores" line only lists this state's own task
    objectives — the action mask already restricts which properties this task can act
    on, so a property it can never touch would just be prompt noise. The numeric
    vector deliberately still carries all four regardless: `--policy_arch original`'s
    `NUMERIC_DIM` is a fixed 8 (4 Lipinski + 4 properties) that every v1/v2 checkpoint's
    `numeric_norm` layer was sized against, so shrinking it to `4 + len(objectives)`
    would reintroduce the exact state_dict shape mismatch `detect_arch()` exists to
    prevent — see `model.py`. (`len(objectives)` is always 3 in this dataset regardless,
    every task combination keeping bbbp and excluding exactly one of qed/drd2/plogp, but
    NUMERIC_DIM isn't derived from that — it's a fixed contract old checkpoints depend
    on.)
    """
    from morse.router.prompt import CONTEXT_SUFFIX

    instr = substitute_smiles(state.instruction_template, state.cur_smiles)
    lip = compute_lipinski(state.cur_smiles)
    scores = {p: SCORERS[p](state.cur_smiles) for p in PROPERTY_ORDER}

    text = instr + CONTEXT_SUFFIX.format(
        mw=lip.mw, logp=lip.logp, hbd=lip.hbd, hba=lip.hba,
        property_scores=", ".join(f"{p}={scores[p]:.2f}" for p in PROPERTY_ORDER
                                  if p in state.objectives),
    )
    numeric = [lip.mw, lip.logp, float(lip.hbd), float(lip.hba)]
    numeric += [scores[p] for p in PROPERTY_ORDER]
    return text, numeric
