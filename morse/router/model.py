"""
Router models: a frozen LLM state encoder and the small policy/value head trained on
top of it.

The LLM is used purely as a sentence encoder — it never generates the action. The state
prompt (including the Lipinski/property-score context as text — see
`morse.router.prompt.CONTEXT_SUFFIX`) goes in, a mean-pooled hidden state comes out, and
`RouterPolicy` maps that embedding (plus, for `arch="original"`, a raw numeric
side-channel — see `RouterPolicy`'s docstring) to a distribution over the five actions.
Only `RouterPolicy` has gradients; the encoder stays frozen and in eval mode throughout.

Because the encoder is frozen and only its pooled output matters, swapping it is cheap:
any HF causal LM works, and `RouterPolicy` sizes itself from `encoder.hidden_size`.
`SUPPORTED_ENCODERS` lists the ones this project targets.
"""
import os
from typing import List, Sequence

import torch
import torch.nn as nn

# Encoders this project targets, with the hidden size each yields (= RouterPolicy's
# input width). Any other HF causal LM id also works; these are just the vetted set.
# `gated` models need a license accepted on the Hub plus an HF token in the environment.
SUPPORTED_ENCODERS = {
    "Qwen/Qwen2.5-0.5B-Instruct":         {"hidden_size": 896, "gated": False},
    "Qwen/Qwen2.5-1.5B-Instruct":         {"hidden_size": 1536, "gated": False},
    "Qwen/Qwen2.5-7B-Instruct":           {"hidden_size": 3584, "gated": False},
    "Qwen/Qwen2.5-3B-Instruct":           {"hidden_size": 2048, "gated": False},
    "mistralai/Mistral-7B-Instruct-v0.3": {"hidden_size": 4096, "gated": False},
    "meta-llama/Llama-3.1-8B-Instruct":   {"hidden_size": 4096, "gated": True},
    "meta-llama/Llama-3.2-3B-Instruct":   {"hidden_size": 3072, "gated": True},
}

DEFAULT_ENCODER = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_QWEN = DEFAULT_ENCODER      # backwards-compatible alias

# Encoder weights live in the repo rather than the user-level HuggingFace cache, so the
# models a run depends on sit next to the editor checkpoints they are used with.
# `ckpts/llm/` is gitignored because these third-party files are re-downloadable.
DEFAULT_LLM_CACHE = "ckpts/llm"


class LLMStateEncoder:
    """Frozen causal LM used as a state encoder (mean-pooled last hidden state).

    Works with any HF causal LM; see SUPPORTED_ENCODERS for the vetted options. The
    pooled width is read from the model config, so switching encoders needs no other
    change — RouterPolicy is built from `encoder.hidden_size`.

    `device="auto"` shards the model across visible GPUs via Accelerate, for when no
    single GPU has room for the weights (~14 GB bf16 at 7B, ~16 GB at 8B).

    `cache_dir` is where the weights are read from / downloaded to, defaulting to the
    repo's `ckpts/llm/`. Pass None to fall back to the user-level HuggingFace cache.
    """

    def __init__(self, model_name: str = DEFAULT_ENCODER, device: str = "cuda:0",
                 dtype: torch.dtype = torch.bfloat16, max_length: int = 512,
                 cache_dir: str = DEFAULT_LLM_CACHE):
        try:
            from transformers import AutoModel, AutoTokenizer
        except ImportError as e:
            raise ImportError(
                "the router's state encoder needs transformers + accelerate; "
                'install them with:  pip install ".[router]"') from e

        self.cache_dir = os.path.abspath(cache_dir) if cache_dir else None
        if self.cache_dir:
            os.makedirs(self.cache_dir, exist_ok=True)
        kw = {"cache_dir": self.cache_dir} if self.cache_dir else {}

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, **kw)
        except OSError as e:
            raise OSError(_encoder_load_hint(model_name, e, self.cache_dir)) from e

        if self.tokenizer.pad_token is None:
            # Qwen / Mistral / Llama all ship without a pad token; batching needs one
            # and eos is the conventional stand-in. Padded positions are masked out of
            # the pooling anyway, so the choice does not affect the embedding.
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Right padding is required, not merely preferred. Mean-pooling a causal LM
        # assumes the pads sit AFTER the real tokens, where no real token can attend to
        # them. Left padding (which several instruct tokenizers default to, since it is
        # what batched *generation* wants) puts them first, shifting the default
        # position_ids of every real token and moving its RoPE phase — the pooled vector
        # would then depend on batch composition. Forcing it here keeps the embedding
        # well-defined no matter which encoder is selected.
        self.tokenizer.padding_side = "right"

        try:
            if device == "auto":
                self.model = AutoModel.from_pretrained(model_name, torch_dtype=dtype,
                                                       device_map="auto", **kw)
                self.device = next(self.model.parameters()).device
            else:
                self.model = AutoModel.from_pretrained(model_name, torch_dtype=dtype,
                                                       **kw).to(device)
                self.device = torch.device(device)
        except OSError as e:
            raise OSError(_encoder_load_hint(model_name, e, self.cache_dir)) from e

        self.model.eval()
        self.model.requires_grad_(False)
        self.max_length = max_length
        self.hidden_size = int(self.model.config.hidden_size)

    @torch.no_grad()
    def encode(self, texts: Sequence[str]) -> torch.Tensor:
        """(B,) texts -> (B, hidden_size) fp32 embeddings, mean-pooled over real tokens."""
        enc = self.tokenizer(list(texts), return_tensors="pt", padding=True,
                             truncation=True, max_length=self.max_length)
        enc = {k: v.to(self.device) for k, v in enc.items()}
        hidden = self.model(**enc).last_hidden_state             # (B, L, H)
        mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
        return pooled.float()


# The encoder used to be Qwen-only; keep the old name working for any external caller.
QwenStateEncoder = LLMStateEncoder


def _encoder_load_hint(model_name: str, err: Exception, cache_dir: str = None) -> str:
    """Turn a bare HF download failure into something actionable — the usual causes are
    a gated repo without a token, or weights that were never actually fetched."""
    info = SUPPORTED_ENCODERS.get(model_name, {})
    lines = [f"could not load encoder {model_name!r}: {err}"]
    if info.get("gated"):
        lines.append(
            f"{model_name} is a gated repo: accept its license on huggingface.co and "
            "export HF_TOKEN=<your token> (or run `huggingface-cli login`).")
    where = f" --cache-dir {cache_dir}" if cache_dir else ""
    lines.append(
        f"Cache dir: {cache_dir or '<default HuggingFace cache>'}\n"
        f"To pre-download: huggingface-cli download {model_name}{where}\n"
        f"  (or run scripts/fetch_encoder.py)\n"
        f"Vetted options: {', '.join(SUPPORTED_ENCODERS)}")
    return "\n".join(lines)


ROUTER_POLICY_ARCHS = ("original", "no_numeric")
DEFAULT_POLICY_ARCH = "original"
NUMERIC_DIM = 8   # mw, logp, hbd, hba, qed, drd2, plogp, bbbp -- see state.NUMERIC_FEATURES
FP_DIM = 2048   # ECFP4 (Morgan, radius=2) bits -- see state.compute_fingerprint
DESCRIPTOR_DIM = 52   # ADMET-AI's full predicted-property row -- see state.compute_descriptor
ROUTER_HIDDEN_SIZE = 256


class RouterPolicy(nn.Module):
    """Policy + value head over the Qwen embedding (+ optionally a numeric side-channel,
    + optionally an ECFP4 fingerprint side-channel).

    Two architectures, selected by `arch`:

    - `"original"` (this is what every v1/v2 checkpoint was trained with):
      `LayerNorm(embedding) concat LayerNorm(numeric, 8)` -> `Linear(hidden+8, 256)`
      -> ReLU -> Dropout -> heads. Lipinski/property scores reach the policy twice —
      once through the prompt text (`morse.router.prompt.CONTEXT_SUFFIX`), once as this
      raw numeric vector — on the reasoning that subword tokenization is a lossy way to
      convey exact magnitudes for a value the policy directly acts on.
    - `"no_numeric"` (default since v3): embedding only, no LayerNorm, straight into
      `Linear(hidden_size, 256)` -> ReLU -> Dropout -> heads. Score values reach
      the policy exclusively through the prompt text now (LLM-input-only, as
      specified) — same one-layer trunk shape as `"original"`, just without the
      numeric branch or its LayerNorm.

    `add_fp` (custom addition, orthogonal to `arch` — composes with either one, not a
    third arch value) concatenates the current molecule's raw ECFP4 fingerprint
    (`state.compute_fingerprint`, `FP_DIM` 0/1 floats, no LayerNorm — it's already a
    bounded binary vector, unlike the very different-scaled Lipinski numbers `numeric`
    carries) onto the trunk input. Motivation: embedding-space analysis found the
    frozen encoder's pooled state clusters
    almost entirely by *which instruction phrasing* a record uses, not by molecule
    structure — i.e. the text channel the policy otherwise depends on for
    structure-aware decisions may be dominated by a channel (instruction wording) it
    shouldn't need to condition on at all. `add_fp` gives the policy an explicit,
    instruction-independent view of the actual molecule so it doesn't have to recover
    that signal from an instruction-dominated embedding.

    `add_descriptor` (custom addition, independent of both `arch` and `add_fp` — any
    combination of the two is valid) concatenates the current molecule's full
    ADMET-AI predicted-property row (`state.compute_descriptor`, `DESCRIPTOR_DIM`=52
    floats: 8 physicochemical + 3 medicinal-chemistry alerts + 41 predicted ADMET/tox
    endpoints — absorption, distribution, metabolism, excretion, toxicity) onto the
    trunk input, through its own `descriptor_norm` LayerNorm (needed here, unlike
    `add_fp`'s raw 0/1 bits — these 52 values span wildly different units and ranges,
    e.g. molecular weight in Daltons vs. a CYP-inhibition probability in [0, 1]).
    Same motivation as `add_fp` (an explicit, instruction-independent view of the
    molecule), from a complementary information source: `add_fp` gives the policy the
    molecule's raw substructure content, `add_descriptor` gives it a pharmacological
    read on that same molecule instead. Essentially free to compute alongside the
    `bbbp` objective score every state already requires — `morse.oracles.
    bbbp`'s ADMET-AI service call already predicts all 52 properties internally and
    previously discarded 51 of them, keeping only `BBB_Martins`.

    `forward()` always accepts `numeric`, `fp`, and `descriptor` so callers
    (`agent.rollout`, `beam.beam_rollout`) never need to know which `arch`/`add_fp`/
    `add_descriptor` a given policy is — they always pass all three (cheap:
    `build_state`/`state.compute_fingerprint`/`state.compute_descriptor` already
    compute them), and this module decides which to actually use. `arch`, `add_fp`,
    and `add_descriptor` are all stored on the instance and included in every
    checkpoint (`train_common._resume_checkpoint`) precisely so `--resume`/
    `load_policy` can rebuild the right-shaped network automatically instead of
    crashing on a state_dict shape mismatch (see `detect_arch`/`detect_addons`).

    `n_actions` is task-specific since v4 (see `agent.task_action_names`) — no action
    mask anymore, every one of the `n_actions` outputs is always legal. Unlike `arch`,
    a mismatched `n_actions` between two different tasks can't be caught by state_dict
    shape alone (bdp/bdq/bpq are all `n_actions=4`) — see `agent.py`'s
    `TASK_EXCLUDED_PROPERTY` and the checkpoint-level `action_names` safety check in
    `train_common._resume_checkpoint`/`load_policy` instead.

    Policy and value share the trunk, as is standard for actor-critic.
    """

    def __init__(self, hidden_size: int, numeric_dim: int = NUMERIC_DIM,
                 n_actions: int = 4, dropout: float = 0.1,
                 arch: str = DEFAULT_POLICY_ARCH, add_fp: bool = False,
                 fp_dim: int = FP_DIM, add_descriptor: bool = False,
                 descriptor_dim: int = DESCRIPTOR_DIM):
        super().__init__()
        if arch not in ROUTER_POLICY_ARCHS:
            raise ValueError(f"arch must be one of {ROUTER_POLICY_ARCHS}, got {arch!r}")
        self.hidden_size = hidden_size
        self.numeric_dim = numeric_dim
        self.n_actions = n_actions
        self.arch = arch
        self.add_fp = add_fp
        self.fp_dim = fp_dim
        self.add_descriptor = add_descriptor
        self.descriptor_dim = descriptor_dim

        if arch == "original":
            self.embed_norm = nn.LayerNorm(hidden_size)
            self.numeric_norm = nn.LayerNorm(numeric_dim)
            trunk_in = hidden_size + numeric_dim
        else:
            self.embed_norm = None
            self.numeric_norm = None
            trunk_in = hidden_size
        if add_fp:
            trunk_in += fp_dim
        if add_descriptor:
            self.descriptor_norm = nn.LayerNorm(descriptor_dim)
            trunk_in += descriptor_dim
        else:
            self.descriptor_norm = None

        self.trunk = nn.Sequential(
            nn.Linear(trunk_in, ROUTER_HIDDEN_SIZE),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.policy_head = nn.Linear(ROUTER_HIDDEN_SIZE, n_actions)
        self.value_head = nn.Linear(ROUTER_HIDDEN_SIZE, 1)

        # Near-zero policy logits at init => an almost uniform distribution over the
        # legal actions, so early training explores instead of committing to whichever
        # action random weights happened to favour.
        nn.init.orthogonal_(self.policy_head.weight, gain=0.01)
        nn.init.zeros_(self.policy_head.bias)

    def forward(self, emb: torch.Tensor, numeric: torch.Tensor = None,
               fp: torch.Tensor = None, descriptor: torch.Tensor = None):
        """emb (B, H), numeric (B, numeric_dim) or None, fp (B, fp_dim) or None,
        descriptor (B, descriptor_dim) or None.

        `numeric` is required if `self.arch == "original"` (raises otherwise) and
        ignored if `self.arch == "no_numeric"`. `fp` is required if `self.add_fp`,
        `descriptor` is required if `self.add_descriptor` (each raises otherwise if
        missing) and ignored if not — callers can always pass all three regardless of
        which arch/add_fp/add_descriptor they're holding.

        Returns (logits, values) — no masking: every one of the `n_actions` outputs is
        always legal (task-specific action space, see class docstring).
        """
        if self.arch == "original":
            if numeric is None:
                raise ValueError("RouterPolicy(arch='original') requires `numeric`")
            parts = [self.embed_norm(emb), self.numeric_norm(numeric)]
        else:
            parts = [emb]
        if self.add_fp:
            if fp is None:
                raise ValueError("RouterPolicy(add_fp=True) requires `fp`")
            parts.append(fp)
        if self.add_descriptor:
            if descriptor is None:
                raise ValueError("RouterPolicy(add_descriptor=True) requires `descriptor`")
            parts.append(self.descriptor_norm(descriptor))
        x = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
        h = self.trunk(x)
        logits = self.policy_head(h)
        values = self.value_head(h).squeeze(-1)
        return logits, values


def detect_arch(state_dict: dict) -> str:
    """Infer a checkpoint's RouterPolicy arch from its state_dict keys, so callers never
    have to remember (or guess wrong) which arch produced a given file — this is the
    check that would have turned today's state_dict shape-mismatch crash into a clear
    "this checkpoint is 'original', not 'no_numeric'" message instead."""
    return "original" if "numeric_norm.weight" in state_dict else "no_numeric"


def detect_addons(state_dict: dict, hidden_size: int, arch: str,
                  numeric_dim: int = NUMERIC_DIM, fp_dim: int = FP_DIM,
                  descriptor_dim: int = DESCRIPTOR_DIM) -> "tuple[bool, bool]":
    """Infer whether a checkpoint's RouterPolicy was built with `add_fp=True` and/or
    `add_descriptor=True`, from the trunk's first Linear layer's input width — same
    shape-inference idea as `detect_arch`, needed because neither flag is itself part
    of the state_dict key names (unlike `arch`, which `numeric_norm.weight`'s
    presence/absence reveals). Checked jointly (not as two independent single-flag
    detectors) because `add_fp`/`add_descriptor` compose freely, so `trunk_in` alone
    is ambiguous between e.g. "fp only" and "descriptor only" unless all four
    (fp, descriptor) combinations are considered at once."""
    trunk_in = state_dict["trunk.0.weight"].shape[1]
    base = hidden_size + (numeric_dim if arch == "original" else 0)
    candidates = {
        (False, False): base,
        (True, False): base + fp_dim,
        (False, True): base + descriptor_dim,
        (True, True): base + fp_dim + descriptor_dim,
    }
    for (add_fp, add_descriptor), width in candidates.items():
        if trunk_in == width:
            return add_fp, add_descriptor
    raise ValueError(
        f"trunk input width {trunk_in} matches none of the expected widths for "
        f"arch={arch!r} ({sorted(set(candidates.values()))}) — this checkpoint may "
        "use a different fp_dim/descriptor_dim/hidden_size than expected.")


def load_policy(path: str, hidden_size: int, device: str = "cuda:0",
                dropout: float = 0.1,
                arch: str = None, add_fp: bool = None, add_descriptor: bool = None,
                n_actions: int = None,
                action_names: List[str] = None) -> RouterPolicy:
    """Load a RouterPolicy from a train_none.py/train_beam.py checkpoint (best.pt or
    last.pt — both are `{policy_state_dict, action_names, policy_arch, ...}` dicts since
    v4; a bare state_dict, as pre-v4 best.pt files were, also still works). `arch=None`
    (default) auto-detects from the state_dict via `detect_arch`; `add_fp=None`/
    `add_descriptor=None` (default) likewise auto-detect via `detect_addons` —
    `evaluate.py` never needs its own `--add_fp`/`--add_descriptor` flags, the
    checkpoint's own trunk shape settles both.

    `action_names`, if given, must match the checkpoint's own saved `action_names`
    (hard error otherwise) — unlike `arch`, a task mismatch can't be caught by
    state_dict shape alone (bdp/bdq/bpq are all `n_actions=4`), so loading the wrong
    task's checkpoint would otherwise silently run with meaningless action semantics
    instead of crashing. Pass `n_actions` explicitly only if you don't have
    `action_names` (e.g. a legacy checkpoint) and want to skip this check.
    """
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and "policy_state_dict" in ckpt:
        state = ckpt["policy_state_dict"]
        ckpt_action_names = ckpt.get("action_names")
    else:
        state = ckpt
        ckpt_action_names = None
    if action_names is not None:
        if ckpt_action_names is None:
            raise ValueError(
                f"{path} has no saved action_names (predates the task-specific action "
                f"space, or was saved without it) — cannot verify it matches "
                f"{action_names!r}. Pass action_names=None (and the right n_actions) "
                "to load it anyway at your own risk.")
        if ckpt_action_names != action_names:
            raise ValueError(
                f"{path} was trained with action_names={ckpt_action_names!r}, but "
                f"{action_names!r} was requested — these have the same length but "
                "different meaning per index, so this is NOT a safe resume/load "
                "(unlike an --policy_arch mismatch, this can't be caught by state_dict "
                "shape alone). Load with the matching --task.")
        n_actions = len(ckpt_action_names)
    elif n_actions is None:
        n_actions = len(ckpt_action_names) if ckpt_action_names is not None else 4
    if arch is None:
        arch = detect_arch(state)
    if add_fp is None or add_descriptor is None:
        detected_fp, detected_descriptor = detect_addons(state, hidden_size, arch)
        add_fp = detected_fp if add_fp is None else add_fp
        add_descriptor = detected_descriptor if add_descriptor is None else add_descriptor
    policy = RouterPolicy(hidden_size=hidden_size, dropout=dropout,
                          n_actions=n_actions, arch=arch, add_fp=add_fp,
                          add_descriptor=add_descriptor)
    policy.load_state_dict(state)
    return policy.to(device).eval()
