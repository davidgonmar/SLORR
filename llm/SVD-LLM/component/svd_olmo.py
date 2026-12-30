"""
SVD low-rank components for OLMo (OLMoLlamaBlock/OLMoForCausalLM)
--------------------------------
Attention (flat on block):
    q_proj   : Linear(d_model, d_model)
    k_proj   : Linear(d_model, d_model)
    v_proj   : Linear(d_model, d_model)
    attn_out : Linear(d_model, d_model)

MLP (flat on block):
    ff_proj  : Linear(d_model, mlp_hidden_size) fused gate+up (SwiGLU splits internally)
    ff_out   : Linear(mlp_hidden_size/2, d_model) down projection
"""
import torch
import torch.nn as nn


class SVD_Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int, rank: int):
        super().__init__()
        self.v_proj = nn.Linear(in_features, rank, bias=False)
        self.u_proj = nn.Linear(rank, out_features, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.u_proj(self.v_proj(x))


def is_olmo(model) -> bool:
    """Return True if model is an OLMoForCausalLM (hf_olmo) instance."""
    return getattr(getattr(model, "config", None), "model_type", "") == "hf_olmo"

def get_olmo_layers(model):
    """Return the ModuleList of OLMoLlamaBlock objects for an OLMoForCausalLM."""
    return model.model.transformer.blocks
