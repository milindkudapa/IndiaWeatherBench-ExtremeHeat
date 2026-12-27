"""Attention-logit check for the graph transformer (follow-up to diag_gt_bf16_culprit.py, which located the bf16 gradient
failure in the processor attention). Prints, per transformer block, the scaled attention logits q.k/sqrt(d) for one real
input: max |logit|, 99.9th percentile, and the mean attention entropy; then the bf16 gradient cosine vs fp32 at 1 step with
the SDPA backend forced to flash attention and to the math backend.
Usage: python replication/scripts/diag_gt_attn_logits.py (from ML-Project/IndiaWeatherBench; 1 GPU)"""
import types
import torch, yaml
import india_benchmark.models.neural_lam.models.graph_transformer as gtmod
from torch.nn.attention import sdpa_kernel, SDPBackend
from india_benchmark.datasets.datamodule import IndiaDataModule
from india_benchmark.models.boundary_forcing_module import BoundaryForcingModule
from india_benchmark.utils.forecast_metrics import lat_weighted_mse

RUNS = "/burg/glab/users/mck2199/IndiaWeatherBench/runs"
dev = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
cfg = yaml.safe_load(open("/burg-archive/home/mck2199/ML-Project/configs/boundary_forcing_gt.yaml"))
variables = cfg["data"]["variables"]
dm = IndiaDataModule(root_dir="/burg/glab/users/mck2199/IndiaWeatherBench/indibench_h5_full", variables=variables,
                     n_input_steps=2, n_output_steps=1, n_test_outoput_steps=1, batch_size=1)
dm.setup(); dm.lat = dm.lat.to(dev)
names = [f.split("/")[-1] for f in dm.data_train.h5_files]
x, y = (t.to(dev) for t in torch.utils.data.default_collate([dm.data_train[names.index("2016-05-20_02.h5")]]))
a = dict(cfg["model"]["net"]["init_args"]); a.update(img_size=[256, 256], variables=variables, n_input_steps=2,
                                                     graph_dir_path="/burg/glab/users/mck2199/IndiaWeatherBench/graphs/multiscale")
for ck in ("gt_baseline_bs32_full/checkpoints/epoch_088.ckpt", "gt_baseline_bs32_ft2/checkpoints/epoch_004.ckpt"):
    m = BoundaryForcingModule(net=gtmod.GraphTransformerLAM(**a), img_size=[256, 256], boundary_pixels=10, variables=variables,
                              vars_to_log=["TMP"], lr=1e-5)
    m.load_state_dict(torch.load(f"{RUNS}/{ck}", map_location="cpu", weights_only=False)["state_dict"])
    m._trainer = types.SimpleNamespace(datamodule=dm)
    m = m.to(dev).eval()
    stats = []
    def hook(block, inp, out):
        xin = inp[0]
        B, N, D = xin.shape
        h = block.norm1(xin)
        qkv = block.qkv(h).reshape(B, N, 3, block.num_heads, D // block.num_heads).permute(2, 0, 3, 1, 4)
        q, k = qkv[0].float(), qkv[1].float()
        hd = q.shape[-1]
        lg = (q[:, :, :512] @ k.transpose(-1, -2)) / hd ** 0.5  # 512 query tokens x all keys, every head
        p = lg.softmax(-1)
        ent = float(-(p * p.clamp_min(1e-30).log()).sum(-1).mean())
        stats.append((float(lg.abs().max()), float(torch.quantile(lg.abs().flatten()[:2_000_000], 0.999)), ent))
    hs = [b.register_forward_hook(hook) for b in m.net.processor]
    with torch.no_grad():
        m.net(x)
    for hd_ in hs: hd_.remove()
    print(f"=== {ck}: per block max|logit|, p99.9 |logit|, mean attention entropy (log 6561 = {torch.log(torch.tensor(6561.)):.2f})", flush=True)
    for i, (mx, p999, ent) in enumerate(stats):
        print(f"  block {i:2d}: max {mx:8.1f}  p99.9 {p999:7.1f}  entropy {ent:5.2f}", flush=True)

    def grad(bf16, backend=None):
        m.train(); m.zero_grad(set_to_none=True)
        ctx = sdpa_kernel(backend) if backend is not None else torch.autocast("cuda", enabled=True, dtype=torch.bfloat16) if False else None
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            if backend is not None:
                with sdpa_kernel(backend):
                    pred = m.unroll_prediction(x, y)
            else:
                pred = m.unroll_prediction(x, y)
            loss = lat_weighted_mse(pred.float(), y, vars=variables, lat=dm.lat)["w_mse_agg"]
        loss.backward()
        return torch.cat([p.grad.float().flatten() for p in m.parameters() if p.grad is not None])
    ref = grad(False)
    cos = lambda u, w: float(torch.nn.functional.cosine_similarity(u, w, dim=0))
    for label, be in (("default backend", None), ("flash", SDPBackend.FLASH_ATTENTION), ("efficient", SDPBackend.EFFICIENT_ATTENTION), ("math", SDPBackend.MATH)):
        try:
            print(f"  bf16 {label:16s} cos vs fp32 {cos(grad(True, be), ref):+.4f}", flush=True)
        except Exception as e:
            print(f"  bf16 {label:16s} failed: {type(e).__name__}: {str(e)[:120]}", flush=True)
    del m; torch.cuda.empty_cache()
print("DONE")
