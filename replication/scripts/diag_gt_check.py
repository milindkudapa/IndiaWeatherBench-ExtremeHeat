"""Midway health check of a graph-transformer checkpoint (QK-norm retrain): per-block attention logits and the agreement
of bf16-autocast gradients with fp32 at 1 and 4 rollout steps (the failure found by diag_gt_*.py on the old checkpoints:
logits 1e6-1e7 in blocks 6-8, bf16 gradient cosine vs fp32 about 0.1 / -0.04). Pass: logits bounded (tens), cosine >= 0.9.
Usage: python replication/scripts/diag_gt_check.py <ckpt> [qk_norm 0|1]   (from ML-Project/IndiaWeatherBench; 1 GPU)"""
import sys, types
import torch, yaml
from india_benchmark.datasets.datamodule import IndiaDataModule
from india_benchmark.models.boundary_forcing_module import BoundaryForcingModule
from india_benchmark.models.neural_lam.models.graph_transformer import GraphTransformerLAM
from india_benchmark.utils.forecast_metrics import lat_weighted_mse

ckpt, qk = sys.argv[1], bool(int(sys.argv[2])) if len(sys.argv) > 2 else True
dev = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
cfg = yaml.safe_load(open("/burg-archive/home/mck2199/ML-Project/configs/boundary_forcing_gt.yaml"))
variables = cfg["data"]["variables"]
dm = IndiaDataModule(root_dir="/burg/glab/users/mck2199/IndiaWeatherBench/indibench_h5_full", variables=variables,
                     n_input_steps=2, n_output_steps=4, n_test_outoput_steps=4, batch_size=1)
dm.setup(); dm.lat = dm.lat.to(dev)
names = [f.split("/")[-1] for f in dm.data_train.h5_files]
a = dict(cfg["model"]["net"]["init_args"])
a.update(img_size=[256, 256], variables=variables, n_input_steps=2, qk_norm=qk,
         graph_dir_path="/burg/glab/users/mck2199/IndiaWeatherBench/graphs/multiscale")
m = BoundaryForcingModule(net=GraphTransformerLAM(**a), img_size=[256, 256], boundary_pixels=10, variables=variables,
                          vars_to_log=["TMP"], lr=1e-5, rollout_checkpointing=True)
m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"], strict=True)
m._trainer = types.SimpleNamespace(datamodule=dm)
m = m.to(dev)
print("checkpoint", ckpt, "qk_norm", qk, flush=True)

for sample in ("2016-05-20_02.h5", "2009-08-10_01.h5"):
    x, y = (t.to(dev) for t in torch.utils.data.default_collate([dm.data_train[names.index(sample)]]))
    stats = []
    def hook(block, inp, out):
        h = block.norm1(inp[0]); B, N, D = h.shape
        q, k, _ = block.qkv(h).reshape(B, N, 3, block.num_heads, D // block.num_heads).permute(2, 0, 3, 1, 4)
        q, k = block.q_norm(q).float(), block.k_norm(k).float()
        lg = (q[:, :, :512] @ k.transpose(-1, -2)) / q.shape[-1] ** 0.5
        p = lg.softmax(-1)
        stats.append((float(lg.abs().max()), float(-(p * p.clamp_min(1e-30).log()).sum(-1).mean())))
    hs = [b.register_forward_hook(hook) for b in m.net.processor]
    m.eval()
    with torch.no_grad():
        m.net(x)
    for h_ in hs: h_.remove()
    print(f"{sample}: per block max|logit| / attention entropy: " + "  ".join(f"{i}:{mx:.0f}/{e:.1f}" for i, (mx, e) in enumerate(stats)), flush=True)

    def grad(bf16, k):
        m.train(); m.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            pred = m.unroll_prediction(x, y[:, :k])
            loss = lat_weighted_mse(pred.float(), y[:, :k], vars=variables, lat=dm.lat)["w_mse_agg"]
        loss.backward()
        return torch.cat([p.grad.float().flatten() for p in m.parameters() if p.grad is not None])
    cos = lambda u, w: float(torch.nn.functional.cosine_similarity(u, w, dim=0))
    for k in (1, 4):
        ref = grad(False, k); ref2 = grad(False, k); g = grad(True, k); g2 = grad(True, k)
        print(f"  k={k}: bf16 vs fp32 cos {cos(g, ref):+.4f} | fp32 repeat {cos(ref, ref2):+.4f} | bf16 repeat {cos(g, g2):+.4f} "
              f"| norms bf16 {g.norm():.3e} fp32 {ref.norm():.3e}", flush=True)
print("DONE")
