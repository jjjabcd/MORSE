"""
Persistent BBBP (blood-brain-barrier penetration) + full ADMET-AI descriptor
prediction service.

ADMET-AI (torch>=2.8, chemprop, rdkit>=2025) is incompatible with the project's main
`drug_design` env, so it runs isolated in its own `admet_ai` env and is driven over a pipe
(the same isolation pattern the plan budgeted for the DRD2 oracle, risk R7). The client is
morse/editor/reference/bbbp.py.

`model.predict()` always computes its full ~52-column property row per molecule (physchem
+ alerts + every predicted ADMET/tox endpoint) regardless of which columns the caller
reads afterward — there is no cheaper "just BBB_Martins" call. This service used to throw
away the other 51 columns; it now returns the whole row too, at no extra compute cost, so
`morse.router.model.RouterPolicy(add_descriptor=True)` (see its docstring) can use them.
`drugbank_path=None` disables ADMET-AI's DrugBank-percentile columns (previously computed
and silently discarded already) -- with it, `model.predict()`'s DataFrame is exactly the
52 raw property columns, nothing more.

Protocol (line-delimited JSON on a DEDICATED stdout channel):
  startup -> "READY\t<json list of the 52 descriptor column names, in response order>"
  <- one request per line : a JSON list of SMILES strings
  -> one response per line : a JSON list of [bbbp_prob, [52 descriptor floats]] pairs,
     aligned to the request (bbbp_prob is BBB_Martins, duplicated out of the 52 for
     backward-compat with bbbp.py's existing single-float contract; both are 0.0 / an
     all-zero 52-vector for an invalid/empty SMILES)
All of ADMET-AI / lightning / chemprop console noise is redirected to stderr so it never
corrupts the response channel.
"""
import json
import os
import sys

# --- carve out a clean response channel, then send all library noise to stderr ---
_resp = os.fdopen(os.dup(1), "w")   # a private copy of the original stdout
os.dup2(2, 1)                        # fd 1 -> stderr, so prints/progress-bars go to stderr

from admet_ai import ADMETModel     # noqa: E402

model = ADMETModel(include_physchem=True, drugbank_path=None, num_workers=0)

# Column order is whatever this model/version produces -- fetched once from a real
# prediction rather than hardcoded, so it's always exactly what later calls will return.
_SCHEMA = model.predict(["C"])
DESCRIPTOR_NAMES = list(_SCHEMA.columns)
BBB_IDX = DESCRIPTOR_NAMES.index("BBB_Martins")

_resp.write("READY\t" + json.dumps(DESCRIPTOR_NAMES) + "\n")
_resp.flush()

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    smiles = json.loads(line)
    results = [[0.0, [0.0] * len(DESCRIPTOR_NAMES)] for _ in smiles]
    valid = [(i, s) for i, s in enumerate(smiles) if s]
    if valid:
        idxs, smis = zip(*valid)
        try:
            df = model.predict(list(smis))          # DataFrame indexed by (valid) SMILES
            df = df[DESCRIPTOR_NAMES]                # enforce the schema's fixed column order
            for i, s in zip(idxs, smis):
                if s in df.index:
                    row = df.loc[s]
                    if row.ndim > 1:                 # dup index -> take first
                        row = row.iloc[0]
                    vec = [float(v) for v in row.tolist()]
                    results[i] = [vec[BBB_IDX], vec]
        except Exception as e:      # never kill the service on a bad batch
            sys.stderr.write(f"[bbbp-service] predict error: {e}\n")
    _resp.write(json.dumps(results) + "\n")
    _resp.flush()
