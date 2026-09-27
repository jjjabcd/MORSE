"""
Minimal LoRA runtime for the released editor adapters.

We roll our own rather than use the `peft` library because the decoder is built
from torch's nn.TransformerDecoderLayer, whose attention packs q/k/v into a single
in_proj Parameter (not the separate nn.Linear q_proj/v_proj that peft targets). So
we wrap the nn.Linear modules that ARE exposed — each layer's attention out_proj and
the two FFN linears — plus the z-conditioning heads (z_film, z_to_mem), and freeze
everything else. Result: one small (<~1 MB) adapter per target over a frozen base,
and a free "KL anchor" (the base = the same model with adapters disabled).
"""
import math
import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """Wraps a frozen nn.Linear with a trainable low-rank update B@A (B init 0 => starts
    as the identity, so injecting adapters does not change the pretrained model)."""
    def __init__(self, base: nn.Linear, r=8, alpha=16, dropout=0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = r
        self.scaling = alpha / r
        self.enabled = True
        self.lora_A = nn.Parameter(torch.zeros(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = self.base(x)
        if self.enabled and self.r > 0:
            out = out + (self.dropout(x) @ self.lora_A.t()) @ self.lora_B.t() * self.scaling
        return out


def default_target(name: str) -> bool:
    """Which fully-qualified nn.Linear names get an adapter.

    Targets each decoder layer's feed-forward linears (linear1, linear2) plus the two
    z-conditioning heads (z_film, z_to_mem). We deliberately do NOT wrap the attention
    out_proj: torch's nn.MultiheadAttention reads `out_proj.weight` as an attribute rather
    than calling it as a module, so a wrapper would break it. FFN + conditioning LoRA is
    ample capacity to steer generation. output2vocab is excluded (weight-tied to embedding)."""
    if "self_attn" in name or "multihead_attn" in name:
        return False
    if name.startswith("decoder.") and (name.endswith("linear1") or name.endswith("linear2")):
        return True
    return name in ("z_film", "z_to_mem")


def inject_lora(model, r=8, alpha=16, dropout=0.05, predicate=default_target):
    """Replace targeted nn.Linear submodules in-place with LoRALinear. Returns the list of
    wrapped module names."""
    wrapped = []
    for mod_name, module in list(model.named_modules()):
        if isinstance(module, LoRALinear):
            continue
        for child_name, child in list(module.named_children()):
            full = f"{mod_name}.{child_name}" if mod_name else child_name
            if isinstance(child, nn.Linear) and not isinstance(child, LoRALinear) and predicate(full):
                setattr(module, child_name, LoRALinear(child, r, alpha, dropout))
                wrapped.append(full)
    return wrapped


def load_lora_state_dict(model, sd):
    missing = model.load_state_dict(sd, strict=False)
    return missing
