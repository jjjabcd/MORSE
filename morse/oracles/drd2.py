"""
DRD2 activity oracle (the ECFP-SVM classifier from Olivecrona et al., as shipped with
mol-coma 0.1.5 / used by the COMA paper's DRD2 benchmark).

The pickle was written with scikit-learn < 0.22, so loading it on a modern stack needs two
small compatibility fixes — with them it runs natively on python 3.10 / sklearn 1.7, and the
py3.7 subprocess the plan budgeted for (risk R7) is not needed:
  1. `sklearn.svm.classes` was renamed to `sklearn.svm._classes` in 0.22 -> alias the module.
  2. SVC's `n_support_`/`probA_`/`probB_` became `_n_support`/`_probA`/`_probB` -> copy them.

Validated: haloperidol 1.000, risperidone 0.983 (known DRD2 antagonists) vs
aspirin 0.000, ethanol 0.005, benzene 0.006.
"""
import os.path as op
import pickle
import sys
import types

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem

rdBase.DisableLog("rdApp.error")

_clf = None


def _load():
    global _clf
    import sklearn.svm
    if "sklearn.svm.classes" not in sys.modules:            # (1) module rename
        shim = types.ModuleType("sklearn.svm.classes")
        shim.__dict__.update(sklearn.svm._classes.__dict__)
        sys.modules["sklearn.svm.classes"] = shim
    with open(op.join(op.dirname(__file__), "clf_py36.pkl"), "rb") as f:
        clf = pickle.load(f)
    d = clf.__dict__                                        # (2) attribute renames
    for old, new in (("n_support_", "_n_support"), ("probA_", "_probA"), ("probB_", "_probB")):
        if new not in d and old in d:
            d[new] = d[old]
    _clf = clf
    return _clf


def _fingerprint(mol):
    fp = AllChem.GetMorganFingerprint(mol, 3, useCounts=True, useFeatures=True)
    nfp = np.zeros((1, 2048), np.int32)
    for idx, v in fp.GetNonzeroElements().items():
        nfp[0, idx % 2048] += int(v)
    return nfp


def drd2(s):
    """SMILES -> predicted DRD2 activity probability in [0, 1] (0.0 if unparseable)."""
    if not s:
        return 0.0
    mol = Chem.MolFromSmiles(s)
    if mol is None:
        return 0.0
    clf = _clf if _clf is not None else _load()
    try:
        # [0, 1] (scalar) not [:, 1] (shape-(1,) array): numpy>=2 forbids float() of an ndim>0 array
        return float(clf.predict_proba(_fingerprint(mol))[0, 1])
    except Exception:
        return 0.0
