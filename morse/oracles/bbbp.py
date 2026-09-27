"""
BBBP (blood-brain-barrier penetration) + full ADMET-AI descriptor oracle client.

Drives the bundled ADMET-AI service over a pipe, so
`bbbp(smiles)` is a drop-in scorer for RewardFunction / e1_evaluate exactly like qed / drd2,
while ADMET-AI's incompatible deps stay in their own env.

The service loads slowly and predicts a batch far faster than one-at-a-time, so results are
cached and `bbbp_batch(list)` warms the cache in a single round-trip (call it on a batch of
generations before the per-molecule reward loop). Every prediction call already computes the
model's full ~52-property row internally (see serve_bbbp.py's docstring), so `bbbp_batch`
caches that whole row too (`_descriptor_cache`) as a side effect at no extra service
round-trip -- `descriptor_batch`/`descriptor` (used by `morse.router.model.RouterPolicy(
add_descriptor=True)`, via `state.compute_descriptor`) just read that same cache, warming it
via the same `bbbp_batch` call if it's cold.

Env override: ADMET_AI_PYTHON = Python executable of an environment containing admet-ai.
"""
import atexit
import importlib.util
import json
import os
import subprocess
import sys
import threading

_SERVICE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bbbp_service.py")


def _resolve_python():
    """Which interpreter runs the (always-subprocess, GPU-isolated) BBBP service:
      1. ADMET_AI_PYTHON if set explicitly (classic two-env setup);
      2. else THIS interpreter, when admet_ai is installed in the current env (the unified
         single-env setup) — still a subprocess, so ADMET-AI's model stays isolated from
         morse's GPU memory;
      3. else the conventional separate `admet_ai` env.
    """
    if os.environ.get("ADMET_AI_PYTHON"):
        return os.environ["ADMET_AI_PYTHON"]
    try:
        if importlib.util.find_spec("admet_ai") is not None:
            return sys.executable
    except Exception:
        pass
    return sys.executable

_proc = None
_cache = {}                # smiles -> BBB_Martins float
_descriptor_cache = {}     # smiles -> list[float], DESCRIPTOR_NAMES order
_descriptor_names = None   # set once, from the service's READY line
_lock = threading.Lock()


def _ensure_service(cuda_device=None):
    """Start (or reuse) the BBBP service subprocess.

    `cuda_device` ("cuda:2" or "2") pins the service to one GPU via CUDA_VISIBLE_DEVICES,
    so the ADMET-AI model can be placed away from the training GPUs. It only applies when
    the process is actually started: an already-running service keeps the device it was
    launched with. Left as None (the default) the subprocess inherits the parent's
    environment exactly as before.
    """
    global _proc, _descriptor_names
    if _proc is not None and _proc.poll() is None:
        return _proc
    py = _resolve_python()
    if not os.path.exists(py):
        raise RuntimeError(f"admet_ai python not found: {py} (set ADMET_AI_PYTHON or "
                           f"install all dependencies with `pip install -e .`).")
    env = None
    if cuda_device:
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ("" if str(cuda_device).lower() == "cpu"
                                       else str(cuda_device).replace("cuda:", ""))
    _proc = subprocess.Popen([py, _SERVICE], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, text=True, bufsize=1, env=env)
    ready = _proc.stdout.readline().strip()          # blocks until the model has loaded
    tag, _, payload = ready.partition("\t")
    if tag != "READY":
        raise RuntimeError(
            f"bbbp service failed to start with {py!r} (got {ready!r}); install "
            "admet-ai or point ADMET_AI_PYTHON to an environment containing it")
    _descriptor_names = json.loads(payload)
    atexit.register(_shutdown)
    return _proc


def _shutdown():
    global _proc
    if _proc is not None:
        try:
            _proc.stdin.close(); _proc.terminate()
        except Exception:
            pass
        _proc = None


def bbbp_batch(smiles_list, cuda_device=None):
    """Predict BBB_Martins for a list of SMILES (cached). Returns list[float] aligned to input.
    `cuda_device` pins the service's GPU on first start (see _ensure_service).

    Also caches each molecule's full ~52-property descriptor row as a side effect (the
    service returns it alongside BBB_Martins at no extra cost, see serve_bbbp.py) --
    `descriptor_batch`/`descriptor` read `_descriptor_cache` directly and only fall back
    to calling this function when it's cold, so a batch already warmed here (e.g. by
    `state.bbbp_warm`, called once per rollout timestep regardless of add_descriptor)
    never triggers a second service round-trip."""
    with _lock:
        todo = [s for s in dict.fromkeys(smiles_list) if s and s not in _cache]
        if todo:
            p = _ensure_service(cuda_device)
            p.stdin.write(json.dumps(todo) + "\n"); p.stdin.flush()
            results = json.loads(p.stdout.readline())
            for s, (bbb, descriptor_row) in zip(todo, results):
                _cache[s] = float(bbb)
                _descriptor_cache[s] = [float(v) for v in descriptor_row]
        return [_cache.get(s, 0.0) if s else 0.0 for s in smiles_list]


def bbbp(smiles, cuda_device=None):
    """Scorer entry point: SMILES -> BBB_Martins probability in [0, 1] (0.0 if invalid).
    `cuda_device` pins the service's GPU on first start (see _ensure_service)."""
    if not smiles:
        return 0.0
    if smiles in _cache:
        return _cache[smiles]
    return bbbp_batch([smiles], cuda_device)[0]


def descriptor_names():
    """The 52 descriptor column names, in the order `descriptor`/`descriptor_batch`
    return them. Only available once the service has actually started (i.e. after the
    first `bbbp`/`bbbp_batch`/`descriptor`/`descriptor_batch` call) -- it comes from the
    live service's own `model.predict()` schema (see serve_bbbp.py), not a hardcoded
    list, so it can't be known before that."""
    return _descriptor_names


def descriptor_batch(smiles_list, cuda_device=None):
    """Predict the full ~52-property ADMET-AI row for a list of SMILES (cached).
    Returns list[list[float]] aligned to input, each inner list `descriptor_names()`
    long (all zeros for an invalid/empty SMILES). Warms via `bbbp_batch` -- same
    service, same round-trip, see its docstring."""
    missing = [s for s in dict.fromkeys(smiles_list) if s and s not in _descriptor_cache]
    if missing:
        bbbp_batch(missing, cuda_device)
    dim = len(_descriptor_names) if _descriptor_names else 0
    return [_descriptor_cache.get(s, [0.0] * dim) if s else [0.0] * dim
           for s in smiles_list]


def descriptor(smiles, cuda_device=None):
    """Scorer entry point: SMILES -> full ~52-property ADMET-AI row (all zeros if
    invalid/empty). `cuda_device` pins the service's GPU on first start."""
    if not smiles:
        return [0.0] * (len(_descriptor_names) if _descriptor_names else 0)
    if smiles in _descriptor_cache:
        return _descriptor_cache[smiles]
    return descriptor_batch([smiles], cuda_device)[0]
