"""CPU checks for GraphTransformerLAM. Run: python replication/tests/test_graph_transformer.py
Uses the real multiscale graph with a tiny hidden size; no data, no GPU."""
import sys, torch
from india_benchmark.models.neural_lam.models.graph_transformer import GraphTransformerLAM
torch.manual_seed(0)
GRAPH = "/burg/glab/users/mck2199/IndiaWeatherBench/graphs/multiscale"
kw = dict(img_size=[256, 256], variables=["a", "b"], n_input_steps=2, graph_dir_path=GRAPH,
          hidden_dim=32, processor_layers=2, num_heads=4)
det = GraphTransformerLAM(**kw).eval()
ens = GraphTransformerLAM(**kw, latent_dim=8).eval()
x = torch.randn(1, 2, 2, 256, 256)
with torch.no_grad():
    y_det = det(x)
assert y_det.shape == (1, 2, 256, 256), y_det.shape

res = ens.load_state_dict(det.state_dict(), strict=False)
assert not res.unexpected_keys, res.unexpected_keys
assert res.missing_keys and all(any(s in k for s in ens.conditioning_param_keys) for k in res.missing_keys), res.missing_keys
assert not any(any(s in k for s in ens.conditioning_param_keys) for k in det.state_dict()), "deterministic key matches conditioning substring"
z1, z2 = torch.randn(1, 8), torch.randn(1, 8)
with torch.no_grad():
    assert torch.allclose(ens(x, latent=z1), y_det, atol=1e-5), "zero-init adaLN must reproduce the deterministic net"
    assert torch.allclose(ens(x), y_det, atol=1e-5), "latent=None -> zeros must reproduce the deterministic net"
    for b in ens.processor:
        torch.nn.init.normal_(b.ada_ln.weight, std=0.1)
    assert not torch.allclose(ens(x, latent=z1), ens(x, latent=z2)), "latent must change the output"
print("zero init / state_dict ok; new tensors:", len(res.missing_keys))

ens2 = GraphTransformerLAM(**kw, latent_dim=8).train()
ens2(x, latent=z1).square().mean().backward()
assert ens2.processor[0].ada_ln.weight.grad.abs().sum() > 0, "no gradient reaches ada_ln from zero init"
# map_latent gets no gradient at init (ada_ln weight is zero), as in DiT; it starts learning once ada_ln moves
assert ens2.mesh_pos_emb.grad.abs().sum() > 0
print("gradients ok")

# parameter count for the full config
full = GraphTransformerLAM(img_size=[256, 256], variables=[f"v{i}" for i in range(39)], n_input_steps=2, graph_dir_path=GRAPH)
n = sum(p.numel() for p in full.parameters()); n_proc = sum(p.numel() for p in full.processor.parameters())
full_ens = GraphTransformerLAM(img_size=[256, 256], variables=[f"v{i}" for i in range(39)], n_input_steps=2, graph_dir_path=GRAPH, latent_dim=32)
n_ens = sum(p.numel() for p in full_ens.parameters())
print(f"full config params: {n/1e6:.2f}M total, {n_proc/1e6:.2f}M processor; with latent_dim=32: {n_ens/1e6:.2f}M (+{(n_ens-n)/1e6:.2f}M)")
print("ALL OK")
