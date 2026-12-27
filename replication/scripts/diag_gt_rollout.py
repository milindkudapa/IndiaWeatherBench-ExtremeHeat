"""Diagnose the failed 4-step rollout fine-tune of the graph transformer (runs gt_baseline_bs32_ft4 / _ft4c).

On one GPU, with the 2-step checkpoint gt_baseline_bs32_ft2/epoch_004 and a real training batch (k=4 output steps):
  A. per-step error of the 4-step rollout at the starting weights (no grad)
  B. loss and gradients with rollout_checkpointing off vs on, under bf16 autocast (as in training) and in fp32
  C. a small overfit run on that fixed batch (AdamW, lr 1e-5) with checkpointing off and on: the loss must go down
Usage: python replication/scripts/diag_gt_rollout.py  (from ML-Project/IndiaWeatherBench; needs a GPU with >= 40 GB)"""
import copy, types, time
import torch, yaml
from india_benchmark.datasets.datamodule import IndiaDataModule
from india_benchmark.models.boundary_forcing_module import BoundaryForcingModule
from india_benchmark.models.neural_lam.models.graph_transformer import GraphTransformerLAM

CKPT = "/burg/glab/users/mck2199/IndiaWeatherBench/runs/gt_baseline_bs32_ft2/checkpoints/epoch_004.ckpt"
CFG = "/burg-archive/home/mck2199/ML-Project/configs/boundary_forcing_gt.yaml"
GRAPH = "/burg/glab/users/mck2199/IndiaWeatherBench/graphs/multiscale"
ROOT = "/burg/glab/users/mck2199/IndiaWeatherBench/indibench_h5_full"
K, BS, SEED = 4, 1, 0
dev = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = False

cfg = yaml.safe_load(open(CFG))
variables = cfg["data"]["variables"]
dm = IndiaDataModule(root_dir=ROOT, variables=variables, n_input_steps=2, n_output_steps=K, n_test_outoput_steps=K, batch_size=BS)
dm.setup()
init_args = dict(cfg["model"]["net"]["init_args"])
init_args.update(img_size=[256, 256], variables=variables, n_input_steps=2, graph_dir_path=GRAPH)


def build(rollout_ckpt):
    net = GraphTransformerLAM(**init_args)
    m = BoundaryForcingModule(net=net, img_size=[256, 256], boundary_pixels=10, variables=variables, vars_to_log=["TMP"],
                              lr=1e-5, rollout_checkpointing=rollout_ckpt)
    sd = torch.load(CKPT, map_location="cpu", weights_only=False)["state_dict"]
    m.load_state_dict(sd, strict=True)
    m._trainer = types.SimpleNamespace(datamodule=dm)
    m.log = lambda *a, **k: None
    m.log_dict = lambda *a, **k: None
    return m.to(dev)


def to_dev(batch):
    return tuple(t.to(dev) for t in batch)


# fixed batches: one late-May afternoon sample (hot, large tendencies) and one random sample
names = [f.split("/")[-1] for f in dm.data_train.h5_files]
i_hot = names.index("2016-05-20_02.h5")
batches = {"2016-05-20_12UTC": to_dev(torch.utils.data.default_collate([dm.data_train[i_hot]])),
           "random": to_dev(torch.utils.data.default_collate([dm.data_train[7777]]))}
dm.lat = dm.lat.to(dev)

print("=== A. per-step error of the 4-step rollout at the ft2 weights (normalized w_mse per step)", flush=True)
from india_benchmark.utils.forecast_metrics import lat_weighted_mse
m0 = build(False).eval()
for name, (x, y) in batches.items():
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        pred = m0.unroll_prediction(x, y)
    per_step = [float(lat_weighted_mse(pred[:, s:s + 1].float(), y[:, s:s + 1], vars=variables, lat=dm.lat)["w_mse_agg"]) for s in range(K)]
    print(f"  {name}: {[round(v, 5) for v in per_step]}  sum {sum(per_step):.5f}", flush=True)
del m0


def loss_and_grads(rollout_ckpt, batch, autocast):
    torch.manual_seed(SEED)
    m = build(rollout_ckpt).train()
    m.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
        loss = m.training_step(batch, 0)
    loss.backward()
    g = torch.cat([p.grad.float().flatten() for p in m.parameters() if p.grad is not None])
    peak = torch.cuda.max_memory_allocated() / 2**30
    torch.cuda.reset_peak_memory_stats()
    del m
    torch.cuda.empty_cache()
    return float(loss), g, peak


print("=== B. checkpointing off vs on: loss, grad norm, cosine, relative difference", flush=True)
for name, batch in batches.items():
    for ac in (True, False):
        try:
            l0, g0, p0 = loss_and_grads(False, batch, ac)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache(); print(f"  {name} {'bf16' if ac else 'fp32'}: no-checkpointing run OOM, skipped", flush=True); continue
        l1, g1, p1 = loss_and_grads(True, batch, ac)
        cos = float(torch.nn.functional.cosine_similarity(g0, g1, dim=0))
        rel = float((g0 - g1).norm() / g0.norm())
        print(f"  {name} {'bf16' if ac else 'fp32'}: loss off {l0:.6f} on {l1:.6f} | grad norm off {g0.norm():.4e} on {g1.norm():.4e} "
              f"| cos {cos:.6f} rel diff {rel:.2e} | peak GB off {p0:.1f} on {p1:.1f}", flush=True)
        del g0, g1


print("=== C. overfit one batch, AdamW lr 1e-5, betas (0.9, 0.95), wd 1e-5, bf16 autocast", flush=True)
x, y = batches["2016-05-20_12UTC"]
for rollout_ckpt in (True, False):
    torch.manual_seed(SEED)
    m = build(rollout_ckpt).train()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-5, betas=(0.9, 0.95), weight_decay=1e-5)
    trace, t0 = [], time.time()
    try:
        for step in range(40):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = m.training_step((x, y), step)
            loss.backward()
            opt.step()
            trace.append(float(loss))
    except torch.OutOfMemoryError:
        print("  no-checkpointing overfit OOM, skipped", flush=True); del m, opt; torch.cuda.empty_cache(); continue
    print(f"  checkpointing {'on ' if rollout_ckpt else 'off'}: loss every 5 steps {[round(v, 5) for v in trace[::5]]} last {trace[-1]:.5f} "
          f"({time.time() - t0:.0f} s)", flush=True)
    del m, opt
    torch.cuda.empty_cache()
print("DONE")
