"""Second diagnostic of the 4-step graph-transformer rollout (follow-up to diag_gt_rollout.py, which showed matching
losses but very different gradients with rollout checkpointing on vs off, and a one-batch overfit whose loss rises).
Hypothesis: the backward pass through 4 autoregressive steps is ill-conditioned in bf16.
  B2. repeatability: same gradient computed twice (checkpointing on) in bf16 and in fp32; cosine between repeats,
      and bf16 vs fp32
  B3. gradient norm per top-level module (bf16 vs fp32), and per rollout step (loss on step s only)
  C2. one-batch overfit, AdamW lr 1e-5, checkpointing on: fp32; bf16 with grad clip 1.0; fp32 with k=2 for reference
Usage: python replication/scripts/diag_gt_rollout2.py (from ML-Project/IndiaWeatherBench; 1 GPU)"""
import types, time
import torch, yaml
from india_benchmark.datasets.datamodule import IndiaDataModule
from india_benchmark.models.boundary_forcing_module import BoundaryForcingModule
from india_benchmark.models.neural_lam.models.graph_transformer import GraphTransformerLAM
from india_benchmark.utils.forecast_metrics import lat_weighted_mse

CKPT = "/burg/glab/users/mck2199/IndiaWeatherBench/runs/gt_baseline_bs32_ft2/checkpoints/epoch_004.ckpt"
CFG = "/burg-archive/home/mck2199/ML-Project/configs/boundary_forcing_gt.yaml"
GRAPH = "/burg/glab/users/mck2199/IndiaWeatherBench/graphs/multiscale"
ROOT = "/burg/glab/users/mck2199/IndiaWeatherBench/indibench_h5_full"
dev = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

cfg = yaml.safe_load(open(CFG))
variables = cfg["data"]["variables"]
init_args = dict(cfg["model"]["net"]["init_args"])
init_args.update(img_size=[256, 256], variables=variables, n_input_steps=2, graph_dir_path=GRAPH)
dm = IndiaDataModule(root_dir=ROOT, variables=variables, n_input_steps=2, n_output_steps=4, n_test_outoput_steps=4, batch_size=1)
dm.setup()
dm.lat = dm.lat.to(dev)
names = [f.split("/")[-1] for f in dm.data_train.h5_files]
x4, y4 = (t.to(dev) for t in torch.utils.data.default_collate([dm.data_train[names.index("2016-05-20_02.h5")]]))


def build():
    net = GraphTransformerLAM(**init_args)
    m = BoundaryForcingModule(net=net, img_size=[256, 256], boundary_pixels=10, variables=variables, vars_to_log=["TMP"],
                              lr=1e-5, rollout_checkpointing=True)
    m.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=False)["state_dict"], strict=True)
    m._trainer = types.SimpleNamespace(datamodule=dm)
    m.log = lambda *a, **k: None
    m.log_dict = lambda *a, **k: None
    return m.to(dev).train()


def grads(m, bf16, k=4, step_only=None):
    m.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        pred = m.unroll_prediction(x4, y4[:, :k])
        if step_only is None:
            loss = lat_weighted_mse(pred.float(), y4[:, :k], vars=variables, lat=dm.lat)["w_mse_agg"]
        else:
            loss = lat_weighted_mse(pred[:, step_only:step_only + 1].float(), y4[:, step_only:step_only + 1], vars=variables, lat=dm.lat)["w_mse_agg"]
    loss.backward()
    per_mod = {}
    for n, p in m.named_parameters():
        if p.grad is not None:
            top = n.split(".")[1] if n.startswith("net.") else n.split(".")[0]
            per_mod[top] = per_mod.get(top, 0.0) + float(p.grad.float().pow(2).sum())
    g = torch.cat([p.grad.float().flatten() for p in m.parameters() if p.grad is not None])
    return float(loss), g, {k_: v ** 0.5 for k_, v in per_mod.items()}


cos = lambda a, b: float(torch.nn.functional.cosine_similarity(a, b, dim=0))
m = build()
print("=== B2. repeatability (checkpointing on, same weights, same batch)", flush=True)
lb1, gb1, mb = grads(m, True); lb2, gb2, _ = grads(m, True)
lf1, gf1, mf = grads(m, False); lf2, gf2, _ = grads(m, False)
print(f"  bf16 repeat: loss {lb1:.6f}/{lb2:.6f} norm {gb1.norm():.3e}/{gb2.norm():.3e} cos {cos(gb1, gb2):.6f}", flush=True)
print(f"  fp32 repeat: loss {lf1:.6f}/{lf2:.6f} norm {gf1.norm():.3e}/{gf2.norm():.3e} cos {cos(gf1, gf2):.6f}", flush=True)
print(f"  bf16 vs fp32: cos {cos(gb1, gf1):.6f}", flush=True)
print("=== B3. gradient norm per module (bf16 | fp32)", flush=True)
for k_ in sorted(mf, key=lambda k_: -mf[k_]):
    print(f"  {k_:20s} {mb.get(k_, 0):.3e} | {mf[k_]:.3e}", flush=True)
print("  per rollout step, fp32, loss on that step only: gradient norm", flush=True)
for s in range(4):
    l, g, _ = grads(m, False, step_only=s)
    print(f"    step {s + 1}: loss {l:.6f} grad norm {g.norm():.3e}", flush=True)
for k in (1, 2):
    lb, gb, _ = grads(m, True, k=k); lf, gf, _ = grads(m, False, k=k)
    print(f"  k={k}: bf16 vs fp32 cos {cos(gb, gf):.6f}, norms {gb.norm():.3e} / {gf.norm():.3e}", flush=True)
del m, gb1, gb2, gf1, gf2
torch.cuda.empty_cache()

print("=== C2. one-batch overfit, AdamW lr 1e-5, betas (0.9, 0.95), 40 steps", flush=True)
for label, bf16, clip, k in [("fp32 k=4", False, None, 4), ("bf16 k=4 clip 1.0", True, 1.0, 4), ("fp32 k=2", False, None, 2)]:
    torch.manual_seed(0)
    m = build()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-5, betas=(0.9, 0.95), weight_decay=1e-5)
    trace, t0 = [], time.time()
    for step in range(40):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            pred = m.unroll_prediction(x4, y4[:, :k])
            loss = lat_weighted_mse(pred.float(), y4[:, :k], vars=variables, lat=dm.lat)["w_mse_agg"]
        loss.backward()
        if clip:
            torch.nn.utils.clip_grad_norm_(m.parameters(), clip)
        opt.step()
        trace.append(float(loss))
    print(f"  {label}: loss every 5 steps {[round(v, 5) for v in trace[::5]]} last {trace[-1]:.5f} peak GB "
          f"{torch.cuda.max_memory_allocated() / 2**30:.1f} ({time.time() - t0:.0f} s)", flush=True)
    del m, opt
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print("DONE")
