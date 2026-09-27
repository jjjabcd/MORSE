"""
COMA-GPT inference — load the frozen foundation + a per-target LoRA adapter and turn a
source molecule into structure-constrained, property-improved analogs.

Minimal use (after `pip install` and fetching the LFS checkpoints):

    from morse.editor.inference import COMAGPTOptimizer
    opt = COMAGPTOptimizer.from_checkpoints("ckpts", benchmark="qed")
    out = opt.optimize("CC(=O)Oc1ccccc1C(=O)O", K=20)   # aspirin
    for cand in out["candidates"]:
        print(cand["smiles"], cand["similarity"])

`benchmark` picks the adapter (qed / drd2 / plogp / bbbp); pass benchmark=None to run the
bare foundation (structure-preserving reconstruction, no property optimization).
"""
import os
import tempfile

import torch
from rdkit.Chem.rdmolfiles import MolFromSmiles

from morse.editor.model import TransformerSmilesVAE
from morse.editor import peft
from morse.editor.tokenizer import InferenceSmilesDataset
from morse.oracles.properties import similarity

BENCHMARKS = ("qed", "drd2", "plogp", "bbbp")


class COMAGPTOptimizer:
    """Foundation + optional LoRA adapter, wrapped for one-call molecular optimization."""

    def __init__(self, config_path, weights_path, char2idx_path,
                 adapter_path=None, lora_r=16, lora_alpha=32, device="cpu"):
        for p in (config_path, weights_path, char2idx_path):
            if not os.path.exists(p):
                raise FileNotFoundError(
                    f"missing checkpoint file: {p}\n"
                    "Large files live in Git LFS — run `git lfs pull` after cloning.")
        self.device = torch.device(device)
        self.char2idx_path = char2idx_path

        # build the model from the shipped config, then load the foundation weights
        model = TransformerSmilesVAE(vocab_size=None, hidden_size=None, latent_size=None,
                                     sos_idx=None, eos_idx=None, pad_idx=None,
                                     device=self.device, filepath_config=config_path)
        model.load_model(weights_path)

        # inject + load the per-target adapter (same r/alpha the adapter was trained with)
        if adapter_path is not None:
            if not os.path.exists(adapter_path):
                raise FileNotFoundError(
                    f"missing adapter: {adapter_path}\nRun `git lfs pull`, or pass benchmark=None "
                    "to use the bare foundation.")
            peft.inject_lora(model, r=lora_r, alpha=lora_alpha)
            peft.load_lora_state_dict(
                model, torch.load(adapter_path, map_location=self.device, weights_only=True))
        model.to(self.device)
        model.eval()
        self.model = model
        self.has_adapter = adapter_path is not None

    @classmethod
    def from_checkpoints(cls, checkpoints_dir="ckpts", benchmark=None,
                         device="cpu", lora_r=16, lora_alpha=32):
        """Resolve paths in the shipped `ckpts/` layout:
            ckpts/foundation/{configs.csv, foundation_final.pt, char2idx.csv}
            ckpts/adapters/{qed,drd2,plogp,bbbp}_lora.pt
        """
        found = os.path.join(checkpoints_dir, "foundation")
        cfg = os.path.join(found, "configs.csv")
        weights = os.path.join(found, "foundation_final.pt")
        char2idx = os.path.join(found, "char2idx.csv")
        adapter = None
        if benchmark not in (None, "none", "foundation"):
            if benchmark not in BENCHMARKS:
                raise ValueError(f"unknown benchmark {benchmark!r}; choose one of {BENCHMARKS} or None")
            adapter = os.path.join(checkpoints_dir, "adapters", f"{benchmark}_lora.pt")
        return cls(cfg, weights, char2idx, adapter, lora_r, lora_alpha, device)

    def optimize(self, smiles, K=20, greedy=False, unique=True, num_beams=1):
        """Generate analogs per source. `smiles` is a SMILES string or a list of them.

        Returns, for a single input, a dict {source, candidates:[{smiles, similarity}, ...]};
        for a list, a list of such dicts (input order preserved). Invalid generations are
        dropped; candidates are sorted by descending similarity to the source.

        `num_beams=1` (default): K candidates via unchanged multinomial-sampling
        generation (K independently-sampled z's, one candidate each). `num_beams>1`: K
        is ignored — one z, beam search of width `num_beams` around it, every one of
        its hypotheses returned as a candidate (not collapsed to a log-prob winner), so
        a caller ranking `candidates` by actual reward (see
        `morse.router.agent.step_env`) picks among them by what the task actually
        cares about, not sequence likelihood. See
        `TransformerSmilesVAE.molecular_transform`'s docstring for why K and num_beams
        don't compose (two different diversity axes, not stacked) and
        `decode_from_z`'s for the beam-search mechanics/cost tradeoff.
        """
        single = isinstance(smiles, str)
        sources = [smiles] if single else list(smiles)

        # ValidationSmilesDataset reads a headerless one-SMILES-per-line file
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as fh:
            fh.write("\n".join(sources) + "\n")
            tmp = fh.name
        try:
            ds = InferenceSmilesDataset(tmp, self.char2idx_path, device=self.device)
            with torch.no_grad():
                dfg = self.model.molecular_transform(ds, K=K, use_tqdm=False, greedy=greedy,
                                                     num_beams=num_beams)
        finally:
            os.unlink(tmp)

        # group generations back to their source (K rows per source, in order)
        by_source = {s: [] for s in sources}
        for src, gen in dfg.values:
            if src in by_source:
                by_source[src].append(gen)

        results = []
        for src in sources:
            seen, cands = set(), []
            for gen in by_source.get(src, []):
                if not gen or MolFromSmiles(gen) is None:
                    continue
                if unique and gen in seen:
                    continue
                seen.add(gen)
                cands.append({"smiles": gen, "similarity": float(similarity(src, gen))})
            cands.sort(key=lambda c: c["similarity"], reverse=True)
            results.append({"source": src, "candidates": cands})
        return results[0] if single else results


def _cli():
    import argparse
    import json

    p = argparse.ArgumentParser(
        prog="morse-editor-optimize",
        description="Optimize a molecule with COMA-GPT (foundation + per-target LoRA adapter).")
    p.add_argument("--checkpoints", default="ckpts", help="path to the ckpts/ directory")
    p.add_argument("--benchmark", default=None, choices=[*BENCHMARKS, "none"],
                   help="which adapter to use; omit / 'none' for the bare foundation")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--smiles", help="a single source SMILES")
    src.add_argument("--input", help="a file of source SMILES, one per line")
    p.add_argument("--K", type=int, default=20, help="candidates per source")
    p.add_argument("--top", type=int, default=5, help="show the top-N most similar candidates")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--json", action="store_true", help="emit JSON instead of a table")
    args = p.parse_args()

    bench = None if args.benchmark in (None, "none") else args.benchmark
    opt = COMAGPTOptimizer.from_checkpoints(args.checkpoints, benchmark=bench, device=args.device)
    if args.smiles:
        inputs = [args.smiles]
    else:
        inputs = [ln.strip() for ln in open(args.input) if ln.strip()]

    out = opt.optimize(inputs, K=args.K)
    out = [out] if isinstance(out, dict) else out
    if args.json:
        print(json.dumps(out, indent=2))
        return
    for r in out:
        print(f"\nsource: {r['source']}   ({len(r['candidates'])} valid / {args.K} generated)")
        for c in r["candidates"][:args.top]:
            print(f"  sim {c['similarity']:.3f}   {c['smiles']}")


if __name__ == "__main__":
    _cli()
