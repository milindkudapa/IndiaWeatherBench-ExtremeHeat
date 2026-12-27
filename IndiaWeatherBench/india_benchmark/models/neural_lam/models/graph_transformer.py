"""GraphTransformerLAM: BaseGNN encoder/decoder (grid -> mesh -> grid, unchanged) with an AIFS/GenCast
style transformer processor over the N_mesh tokens instead of GraphLAM's InteractionNet stack.

Latent conditioning (latent_dim > 0, used by the CRPS ensemble) is adaLN-Zero as in DiT. With
c = map_latent(latent) (B, hidden) each block computes
    (s_a, t_a, g_a, s_m, t_m, g_m) = ada_ln(gelu(c)).chunk(6)          # all zero at init
    x = x + (1 + g_a) * Attn( LN1(x) * (1 + s_a) + t_a )
    x = x + (1 + g_m) * MLP ( LN2(x) * (1 + s_m) + t_m )
ada_ln weight and bias are zero-initialised, so at init every block is exactly the unconditioned
pre-LN block (scale 1, shift 0, residual branch weight 1) for any latent, and a deterministic
checkpoint loads with only `map_latent.*` / `*.ada_ln.*` missing.
"""
from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F
from india_benchmark.models.neural_lam import utils
from india_benchmark.models.neural_lam.models.base_gnn import BaseGNN


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio, dropout, conditioned, qk_norm=False):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads, self.dropout = num_heads, dropout
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        # QK-normalisation (ViT-22B): LayerNorm on q and k per head bounds the attention logits. Without it the trained
        # model grew logits of 1e6-1e7 in some blocks (collapsed one-hot attention), which made bf16 gradients meaningless.
        self.q_norm = nn.LayerNorm(dim // num_heads) if qk_norm else nn.Identity()
        self.k_norm = nn.LayerNorm(dim // num_heads) if qk_norm else nn.Identity()
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_ratio * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(mlp_ratio * dim, dim)
        )
        self.ada_ln = None
        if conditioned:
            self.ada_ln = nn.Linear(dim, 6 * dim)
            nn.init.zeros_(self.ada_ln.weight)
            nn.init.zeros_(self.ada_ln.bias)

    def attn(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.num_heads, D // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k = self.q_norm(q).to(v.dtype), self.k_norm(k).to(v.dtype)  # LayerNorm runs in fp32 under autocast
        x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        return self.proj(x.transpose(1, 2).reshape(B, N, D))

    def forward(self, x, cond=None):
        # x: (B, N, D); cond: (B, D) or None
        if self.ada_ln is None or cond is None:
            x = x + self.attn(self.norm1(x))
            return x + self.mlp(self.norm2(x))
        s_a, t_a, g_a, s_m, t_m, g_m = self.ada_ln(F.gelu(cond)).unsqueeze(1).chunk(6, dim=-1)
        x = x + (1 + g_a) * self.attn(self.norm1(x) * (1 + s_a) + t_a)
        return x + (1 + g_m) * self.mlp(self.norm2(x) * (1 + s_m) + t_m)


class GraphTransformerLAM(BaseGNN):
    conditioning_param_keys = ["map_latent.", ".ada_ln."]

    def __init__(
        self,
        img_size: List[int],
        variables: List[str],
        n_input_steps: int,
        graph_dir_path: str,
        hidden_dim: int = 512,
        hidden_layers: int = 1,
        processor_layers: int = 16,
        num_heads: int = 8,
        mlp_ratio: int = 4,
        dropout: float = 0.0,
        latent_dim: int = 0,
        qk_norm: bool = False,
    ):
        super().__init__(
            img_size=img_size,
            variables=variables,
            n_input_steps=n_input_steps,
            graph_dir_path=graph_dir_path,
            hidden_dim=hidden_dim,
            hidden_layers=hidden_layers,
        )
        assert not self.hierarchical, "GraphTransformerLAM does not use a hierarchical mesh graph"
        self.latent_dim = latent_dim
        utils.rank_zero_print(
            f"Edges in subgraphs: g2m={self.g2m_edges}, m2g={self.m2g_edges}; "
            f"transformer processor over {self.num_mesh_nodes} mesh tokens"
        )
        mesh_dim = self.mesh_static_features.shape[1]
        self.mesh_embedder = utils.make_mlp([mesh_dim] + self.mlp_blueprint_end)
        self.mesh_pos_emb = nn.Parameter(torch.zeros(self.num_mesh_nodes, hidden_dim))
        self.processor = nn.ModuleList(
            [TransformerBlock(hidden_dim, num_heads, mlp_ratio, dropout, latent_dim > 0, qk_norm) for _ in range(processor_layers)]
        )
        self.processor_norm = nn.LayerNorm(hidden_dim)
        if latent_dim > 0:
            self.map_latent = nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
        self._cond = None

    def get_num_mesh(self):
        return self.mesh_static_features.shape[0], 0

    def embedd_mesh_nodes(self):
        return self.mesh_embedder(self.mesh_static_features)  # (N_mesh, d_h)

    def process_step(self, mesh_rep):
        # mesh_rep: (B, N_mesh, d_h)
        x = mesh_rep + self.mesh_pos_emb
        for block in self.processor:
            x = block(x, self._cond)
        return self.processor_norm(x)

    def forward(self, prev_states, latent=None):
        """prev_states: (B, n_steps, c, h, w); latent: (B, latent_dim) or None (zeros when latent_dim > 0)."""
        if self.latent_dim > 0:
            if latent is None:
                latent = prev_states.new_zeros(prev_states.shape[0], self.latent_dim)
            self._cond = self.map_latent(latent)
        try:
            return super().forward(prev_states)
        finally:
            self._cond = None
