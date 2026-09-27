"""Inference runtime for MORSE property-specific editor networks.

Quick start (after `pip install .` and `git lfs pull`):

    from morse.editor import COMAGPTOptimizer
    opt = COMAGPTOptimizer.from_checkpoints("ckpts/editor", benchmark="qed")
    print(opt.optimize("CC(=O)Oc1ccccc1C(=O)O", K=20))
"""
__version__ = "0.1.0"

from morse.editor.model import TransformerSmilesVAE
from morse.editor.inference import COMAGPTOptimizer

__all__ = ["TransformerSmilesVAE", "COMAGPTOptimizer"]
