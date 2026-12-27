"""CPU checks for the 2026-10-29 package changes. Run: python replication/tests/test_rollout_sidecar.py
1. rollout_checkpointing: identical loss and gradients to the plain multi-step rollout.
2. init_from_ckpt in the base module: round trip through a saved checkpoint.
3. eval_member_chunk: chunked members give the same output as all-at-once for the same latents.
4. IndiaDataset sidecar: a variable present in the sidecar file wins over the main file.
5. Flux de-accumulation rule used by build_land_sidecar.py, incl. the month boundary.
Tiny shapes only (no real data, no GPU)."""
import os, sys, tempfile, types, json, numpy as np, torch, h5py
from india_benchmark.models.networks.unet import Unet
from india_benchmark.models.boundary_forcing_module import BoundaryForcingModule
from india_benchmark.models.boundary_forcing_crps_module import BoundaryForcingCRPSModule
from india_benchmark.datasets.india_dataset import IndiaDataset
torch.manual_seed(0)

V, T, H = 2, 2, 16
VARS = ["a", "b"]

class StubDM:  # the only datamodule methods the modules touch
    def __init__(self):
        self.lat = torch.linspace(6, 36, H)
        self.hparams = types.SimpleNamespace(lead_time=6)
        self.s = torch.tensor([2.0, 3.0]).view(1, V, 1, 1); self.m = torch.tensor([0.5, -0.5]).view(1, V, 1, 1)
    def _b(self, x, t): return t.unsqueeze(1) if x.dim() == 5 else t
    def normalize(self, x): return (x - self._b(x, self.m)) / self._b(x, self.s)
    def denormalize(self, x): return x * self._b(x, self.s) + self._b(x, self.m)
    def normalize_diff(self, x): return x / self._b(x, self.s)
    def denormalize_diff(self, x): return x * self._b(x, self.s)

def attach(mod):
    mod._trainer = types.SimpleNamespace(datamodule=StubDM())
    mod.log = lambda *a, **k: None          # Lightning logging needs a real trainer
    mod.log_dict = lambda *a, **k: None
    return mod

def batch(k):
    torch.manual_seed(1)
    return torch.randn(2, T, V, H, H), torch.randn(2, k, V, H, H)

def grads(mod):
    return torch.cat([p.grad.flatten() for p in mod.parameters() if p.grad is not None])

# 1. deterministic rollout checkpointing
def det(flag):
    torch.manual_seed(2)
    net = Unet(variables=VARS, n_input_steps=T, hidden_channels=8, ch_mults=[1, 2], n_blocks=1)
    m = attach(BoundaryForcingModule(net=net, img_size=[H, H], boundary_pixels=2, variables=VARS, vars_to_log=VARS, lr=1e-3,
                                     rollout_checkpointing=flag))
    loss = m.training_step(batch(3), 0); loss.backward()
    return loss.item(), grads(m)
l0, g0 = det(False); l1, g1 = det(True)
assert abs(l0 - l1) < 1e-6 and torch.allclose(g0, g1, atol=1e-6), (l0, l1)
print("rollout_checkpointing ok", round(l0, 5))

# 2. init_from_ckpt round trip (base module)
torch.manual_seed(3)
net = Unet(variables=VARS, n_input_steps=T, hidden_channels=8, ch_mults=[1, 2], n_blocks=1)
src = BoundaryForcingModule(net=net, img_size=[H, H], boundary_pixels=2, variables=VARS, vars_to_log=VARS, lr=1e-3)
with tempfile.TemporaryDirectory() as d:
    p = os.path.join(d, "x.ckpt"); torch.save({"state_dict": src.state_dict()}, p)
    net2 = Unet(variables=VARS, n_input_steps=T, hidden_channels=8, ch_mults=[1, 2], n_blocks=1)
    dst = BoundaryForcingModule(net=net2, img_size=[H, H], boundary_pixels=2, variables=VARS, vars_to_log=VARS, lr=1e-3, init_from_ckpt=p)
    assert all(torch.equal(a, b) for a, b in zip(src.net.state_dict().values(), dst.net.state_dict().values()))
    # and into an ensemble net (latent layers allowed missing), through the CRPS module's pass-through
    net3 = Unet(variables=VARS, n_input_steps=T, hidden_channels=8, ch_mults=[1, 2], n_blocks=1, latent_dim=4)
    ens = BoundaryForcingCRPSModule(net=net3, img_size=[H, H], boundary_pixels=2, variables=VARS, vars_to_log=VARS, lr=1e-3,
                                    latent_dim=4, init_from_ckpt=p, tw_vars=[])
    assert torch.equal(ens.net.final.weight, src.net.final.weight)
print("init_from_ckpt ok")

# 3. eval_member_chunk == unchunked for identical latents
def ens_pred(chunk):
    torch.manual_seed(4)
    net = Unet(variables=VARS, n_input_steps=T, hidden_channels=8, ch_mults=[1, 2], n_blocks=1, latent_dim=4)
    for mod in net.modules():
        if hasattr(mod, "noise_affine"): torch.nn.init.normal_(mod.noise_affine.weight, std=0.1)
    m = attach(BoundaryForcingCRPSModule(net=net, img_size=[H, H], boundary_pixels=2, variables=VARS, vars_to_log=VARS, lr=1e-3,
                                         latent_dim=4, n_members=4, n_members_eval=6, eval_member_chunk=chunk, tw_vars=[]))
    x, y = batch(2)
    torch.manual_seed(5)
    with torch.no_grad():
        return torch.stack([p for _, p in m.unroll_members(x, y, 6)], dim=2)
assert torch.allclose(ens_pred(0), ens_pred(4), atol=1e-6)
print("eval_member_chunk ok")

# 4. sidecar precedence
with tempfile.TemporaryDirectory() as d:
    os.makedirs(f"{d}/main"); os.makedirs(f"{d}/side")
    for i in range(3):
        name = f"2001-01-01_0{i}.h5"
        with h5py.File(f"{d}/main/{name}", "w") as f:
            f["a"] = np.full((H, H), 1.0, np.float32); f["b"] = np.full((H, H), 5.0, np.float32)   # stale b
        with h5py.File(f"{d}/side/{name}", "w") as g:
            g["b"] = np.full((H, H), 9.0, np.float32)
    npz = {k: torch.tensor([0.0, 0.0]) if "mean" in k else torch.tensor([1.0, 1.0]) for k in ["mean", "std", "diff_mean", "diff_std"]}
    ds = IndiaDataset(dataset_path=f"{d}/main", variables=VARS, norm_params=npz, n_input_steps=2, n_output_steps=1, sidecar_path=f"{d}/side")
    X, Y = ds[0]
    assert X.shape == (2, 2, H, H) and float(X[0, 0, 0, 0]) == 1.0 and float(X[0, 1, 0, 0]) == 9.0
    ds2 = IndiaDataset(dataset_path=f"{d}/main", variables=VARS, norm_params=npz, n_input_steps=2, n_output_steps=1)
    assert float(ds2[0][0][0, 1, 0, 0]) == 5.0
print("sidecar ok")

# 5. flux de-accumulation rule (ERA5-Land accumulations restart at 00 UTC; 00 UTC file = full previous day)
acc = {6: 100.0, 12: 300.0, 18: 350.0, 0: 360.0}         # J m-2 at 06, 12, 18 and next-day 00 UTC
prev_month_last18 = 340.0                                 # 18 UTC step from the previous month (for a 00 UTC on the 1st)
def flux(h, acc_t, acc_prev): return (acc_t - (0.0 if h == 6 else acc_prev)) / 21600
assert abs(flux(6, 100.0, None) * 21600 - 100.0) < 1e-9
assert abs(flux(12, 300.0, 100.0) * 21600 - 200.0) < 1e-9
assert abs(flux(0, 360.0, 350.0) * 21600 - 10.0) < 1e-9
assert abs(flux(0, 360.0, prev_month_last18) * 21600 - 20.0) < 1e-9
print("flux rule ok")
print("ALL OK")
