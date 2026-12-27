"""Find which part of the graph transformer breaks its gradients under bf16 autocast.
diag_gt_precision.py: bf16 gradients disagree with fp32 (cosine 0.20 at 1 step, -0.04 at 4 steps) while TF32 agrees (0.97);
the UNet is fine in bf16. Here: bf16 autocast with one component at a time forced to fp32 (autocast off, inputs cast up),
gradient cosine vs an fp32 reference and step time, at 1 and 4 rollout steps.
Usage: python replication/scripts/diag_gt_bf16_culprit.py (from ML-Project/IndiaWeatherBench; 1 GPU)"""
import types, time, contextlib
import torch, yaml
import india_benchmark.models.neural_lam.models.graph_transformer as gtmod
from india_benchmark.datasets.datamodule import IndiaDataModule
from india_benchmark.models.boundary_forcing_module import BoundaryForcingModule
from india_benchmark.utils.forecast_metrics import lat_weighted_mse

RUNS = "/burg/glab/users/mck2199/IndiaWeatherBench/runs"
GRAPH = "/burg/glab/users/mck2199/IndiaWeatherBench/graphs/multiscale"
ROOT = "/burg/glab/users/mck2199/IndiaWeatherBench/indibench_h5_full"
dev = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
cfg = yaml.safe_load(open("/burg-archive/home/mck2199/ML-Project/configs/boundary_forcing_gt.yaml"))
variables = cfg["data"]["variables"]
dm = IndiaDataModule(root_dir=ROOT, variables=variables, n_input_steps=2, n_output_steps=4, n_test_outoput_steps=4, batch_size=1)
dm.setup()
dm.lat = dm.lat.to(dev)
names = [f.split("/")[-1] for f in dm.data_train.h5_files]
x4, y4 = (t.to(dev) for t in torch.utils.data.default_collate([dm.data_train[names.index("2016-05-20_02.h5")]]))

a = dict(cfg["model"]["net"]["init_args"]); a.update(img_size=[256, 256], variables=variables, n_input_steps=2, graph_dir_path=GRAPH)
m = BoundaryForcingModule(net=gtmod.GraphTransformerLAM(**a), img_size=[256, 256], boundary_pixels=10, variables=variables,
                          vars_to_log=["TMP"], lr=1e-5, rollout_checkpointing=True)
m.load_state_dict(torch.load(f"{RUNS}/gt_baseline_bs32_ft2/checkpoints/epoch_004.ckpt", map_location="cpu", weights_only=False)["state_dict"])
m._trainer = types.SimpleNamespace(datamodule=dm)
m = m.to(dev).train()
net = m.net


def up(x):
    return x.float() if torch.is_tensor(x) and x.is_floating_point() else x


def fp32_forward(orig):
    def f(*args, **kw):
        with torch.autocast("cuda", enabled=False):
            return orig(*[up(x) for x in args], **{k: up(v) for k, v in kw.items()})
    return f


ORIG_SDPA = torch.nn.functional.scaled_dot_product_attention


def sdpa_fp32(q, k, v, **kw):
    with torch.autocast("cuda", enabled=False):
        return ORIG_SDPA(q.float(), k.float(), v.float(), **kw).to(q.dtype)


@contextlib.contextmanager
def forced_fp32(modules=(), sdpa=False):
    saved = [(mod, mod.forward) for mod in modules]
    for mod, orig in saved:
        mod.forward = fp32_forward(orig)
    if sdpa:
        gtmod.F.scaled_dot_product_attention = sdpa_fp32
    try:
        yield
    finally:
        for mod, orig in saved:
            mod.forward = orig
        gtmod.F.scaled_dot_product_attention = ORIG_SDPA


def grad(bf16, k):
    m.zero_grad(set_to_none=True)
    torch.cuda.synchronize(); t0 = time.time()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        pred = m.unroll_prediction(x4, y4[:, :k])
        loss = lat_weighted_mse(pred.float(), y4[:, :k], vars=variables, lat=dm.lat)["w_mse_agg"]
    loss.backward()
    torch.cuda.synchronize()
    return torch.cat([p.grad.float().flatten() for p in m.parameters() if p.grad is not None]), time.time() - t0


cos = lambda u, w: float(torch.nn.functional.cosine_similarity(u, w, dim=0))
blocks = list(net.processor)
attn_parts = [b.qkv for b in blocks] + [b.proj for b in blocks]
mlps_out = [net.grid_embedder, net.g2m_embedder, net.m2g_embedder, net.mesh_embedder, net.encoding_grid_mlp, net.output_map]
VARIANTS = {
    "bf16 everywhere": dict(),
    "fp32 SDPA only": dict(sdpa=True),
    "fp32 attention qkv/proj + SDPA": dict(modules=attn_parts, sdpa=True),
    "fp32 processor blocks": dict(modules=blocks),
    "fp32 processor_norm": dict(modules=[net.processor_norm]),
    "fp32 g2m_gnn + m2g_gnn": dict(modules=[net.g2m_gnn, net.m2g_gnn]),
    "fp32 embedders + output_map": dict(modules=mlps_out),
    "fp32 all but processor blocks": dict(modules=mlps_out + [net.g2m_gnn, net.m2g_gnn, net.processor_norm]),
}
for k in (1, 4):
    grad(False, k)
    ref, t_ref = grad(False, k)
    ref2, _ = grad(False, k)
    print(f"--- k={k}: fp32 reference repeat cos {cos(ref, ref2):.4f}, {t_ref:.2f} s/iter", flush=True)
    for name, spec in VARIANTS.items():
        with forced_fp32(**spec):
            grad(True, k)
            g, t = grad(True, k)
            g2, _ = grad(True, k)
        print(f"  {name:32s} cos vs fp32 {cos(g, ref):+.4f}  repeat {cos(g, g2):+.4f}  norm {g.norm():.3e} (fp32 {ref.norm():.3e})  {t:.2f} s/iter", flush=True)
print("DONE")
