"""Third diagnostic: which training precision gives correct gradients for the graph transformer, and how fast.
diag_gt_rollout2.py showed bf16-mixed gradients are noise-dominated (repeat cosine 0.32, bf16 vs fp32 cosine 0.10 even
at 1 step) while fp32 is repeatable (0.96) and a one-batch overfit converges. Here, per precision mode, versus a full
fp32 (TF32 off) reference on the same weights and batch: gradient cosine and norm at k=1 and k=4, and the time of a
forward+backward pass at k=4. Also the UNet (bf16 vs fp32 at k=1) to see whether the UNet runs were affected.
Modes: fp32 (TF32 off); tf32 (fp32 weights/activations, TF32 matmuls with fp32 accumulation); bf16-mixed autocast.
Usage: python replication/scripts/diag_gt_precision.py (from ML-Project/IndiaWeatherBench; 1 GPU)"""
import types, time
import torch, yaml
from india_benchmark.datasets.datamodule import IndiaDataModule
from india_benchmark.models.boundary_forcing_module import BoundaryForcingModule
from india_benchmark.models.neural_lam.models.graph_transformer import GraphTransformerLAM
from india_benchmark.models.networks.unet import Unet
from india_benchmark.utils.forecast_metrics import lat_weighted_mse

RUNS = "/burg/glab/users/mck2199/IndiaWeatherBench/runs"
GRAPH = "/burg/glab/users/mck2199/IndiaWeatherBench/graphs/multiscale"
ROOT = "/burg/glab/users/mck2199/IndiaWeatherBench/indibench_h5_full"
dev = torch.device("cuda")
cfg = yaml.safe_load(open("/burg-archive/home/mck2199/ML-Project/configs/boundary_forcing_gt.yaml"))
variables = cfg["data"]["variables"]
dm = IndiaDataModule(root_dir=ROOT, variables=variables, n_input_steps=2, n_output_steps=4, n_test_outoput_steps=4, batch_size=1)
dm.setup()
dm.lat = dm.lat.to(dev)
names = [f.split("/")[-1] for f in dm.data_train.h5_files]
x4, y4 = (t.to(dev) for t in torch.utils.data.default_collate([dm.data_train[names.index("2016-05-20_02.h5")]]))


def build(kind):
    if kind == "gt":
        a = dict(cfg["model"]["net"]["init_args"]); a.update(img_size=[256, 256], variables=variables, n_input_steps=2, graph_dir_path=GRAPH)
        net, ck = GraphTransformerLAM(**a), f"{RUNS}/gt_baseline_bs32_ft2/checkpoints/epoch_004.ckpt"
    else:
        net = Unet(variables=variables, n_input_steps=2, hidden_channels=64, ch_mults=[1, 2, 4], mid_attn=False, n_blocks=2)
        ck = f"{RUNS}/unet_baseline_bs32_full/checkpoints/epoch_099.ckpt"
    m = BoundaryForcingModule(net=net, img_size=[256, 256], boundary_pixels=10, variables=variables, vars_to_log=["TMP"],
                              lr=1e-5, rollout_checkpointing=True)
    m.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["state_dict"], strict=True)
    m._trainer = types.SimpleNamespace(datamodule=dm)
    return m.to(dev).train()


def grad(m, mode, k):
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = (mode == "tf32")
    m.zero_grad(set_to_none=True)
    torch.cuda.synchronize(); t0 = time.time()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(mode == "bf16")):
        pred = m.unroll_prediction(x4, y4[:, :k])
        loss = lat_weighted_mse(pred.float(), y4[:, :k], vars=variables, lat=dm.lat)["w_mse_agg"]
    loss.backward()
    torch.cuda.synchronize()
    return torch.cat([p.grad.float().flatten() for p in m.parameters() if p.grad is not None]), time.time() - t0


cos = lambda a, b: float(torch.nn.functional.cosine_similarity(a, b, dim=0))
for kind, ks in (("gt", (1, 4)), ("unet", (1, 4))):
    m = build(kind)
    for k in ks:
        grad(m, "fp32", k)  # warm-up
        ref, t_ref = grad(m, "fp32", k)
        ref2, _ = grad(m, "fp32", k)
        line = f"{kind} k={k}: fp32 repeat cos {cos(ref, ref2):.4f}, norm {ref.norm():.3e}, {t_ref:.2f} s/iter"
        for mode in ("tf32", "bf16"):
            grad(m, mode, k)
            g, t = grad(m, mode, k)
            g2, _ = grad(m, mode, k)
            line += f" | {mode}: cos vs fp32 {cos(g, ref):.4f}, repeat cos {cos(g, g2):.4f}, norm {g.norm():.3e}, {t:.2f} s/iter"
        print(line, flush=True)
    del m
    torch.cuda.empty_cache()
print("DONE")
