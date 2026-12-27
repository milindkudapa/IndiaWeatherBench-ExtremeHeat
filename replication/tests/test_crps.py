"""CPU checks for the CRPS ensemble model. Run: python replication/tests/test_crps.py
Tiny shapes only (no data, no GPU). Fails loudly if the CRPS math, the latent conditioning,
the zero init or the checkpoint-loading path breaks."""
import itertools, math, sys, torch
from india_benchmark.utils.forecast_metrics import (
    crps_ensemble, lat_weighted_crps, lat_weighted_ssr, lat_weighted_twcrps, multiscale_crps, lat_weighted_brier,
)
from india_benchmark.models.networks.unet import Unet
import india_benchmark.models.boundary_forcing_module as bfm            # import check (LR fix)
import india_benchmark.models.boundary_forcing_crps_module as crps_mod  # import check
torch.manual_seed(0)

# 1. CRPS: sorted-sum formula == brute force, for fair (alpha=1) and standard (alpha=0)
B, M = 3, 5
pred, y = torch.randn(B, M, 2, 4, 4), torch.randn(B, 2, 4, 4)
skill = (pred - y[:, None]).abs().mean(1)
pairs = sum((pred[:, i] - pred[:, j]).abs() for i, j in itertools.combinations(range(M), 2))
for alpha, coef in [(1.0, 1 / (M * (M - 1))), (0.0, 1 / M**2), (0.95, 0.95 / (M * (M - 1)) + 0.05 / M**2)]:
    assert torch.allclose(crps_ensemble(pred, y, alpha), skill - coef * pairs, atol=1e-6), alpha
# fair CRPS of a Gaussian ensemble vs analytic CRPS of N(0,1): E = 1/sqrt(pi) - ... check the known value for y=0:
#   CRPS(N(0,1), 0) = sigma*(2*pdf(0) - 1/sqrt(pi)) = 0.7979 - 0.5642 = 0.2337 (fair estimator is unbiased for any M)
big = torch.randn(20000, 4, 1)
est = crps_ensemble(big, torch.zeros(20000, 1), 1.0).mean().item()
assert abs(est - 0.2337) < 0.01, est
# identical members -> CRPS == MAE; gradient flows
same = torch.randn(2, 1, 3).repeat(1, M, 1).requires_grad_()
c = crps_ensemble(same, torch.zeros(2, 3), 1.0); c.sum().backward()
assert torch.allclose(c, same[:, 0].abs()) and same.grad is not None
d = lat_weighted_crps(pred.unsqueeze(2), y.unsqueeze(1), vars=["a", "b"], lat=torch.linspace(6, 36, 4), alpha=1.0, postfix="_x")
assert set(d) == {"crps_a_x", "crps_b_x", "crps_agg_x"}
assert torch.allclose(d["crps_agg_x"], (d["crps_a_x"] + d["crps_b_x"]) / 2, atol=1e-6)
s = lat_weighted_ssr(pred.unsqueeze(2), y.unsqueeze(1), vars=["a", "b"], lat=torch.linspace(6, 36, 4))
assert all(v > 0 for v in s.values())
print("crps metrics ok", round(est, 4))

# 2. UNet latent conditioning: zero init == deterministic UNet; latent changes output after a perturbation
V, T = 3, 2
det = Unet(variables=["a", "b", "c"], n_input_steps=T, hidden_channels=8, ch_mults=[1, 2], n_blocks=1)
ens = Unet(variables=["a", "b", "c"], n_input_steps=T, hidden_channels=8, ch_mults=[1, 2], n_blocks=1, latent_dim=5)
res = ens.load_state_dict(det.state_dict(), strict=False)
assert not res.unexpected_keys, res.unexpected_keys
assert all(k.startswith("map_latent.") or ".noise_affine." in k for k in res.missing_keys), res.missing_keys
assert len(res.missing_keys) > 0
x = torch.randn(2, T, V, 16, 16)
z1, z2 = torch.randn(2, 5), torch.randn(2, 5)
with torch.no_grad():
    assert torch.allclose(ens(x, latent=z1), det(x), atol=1e-6), "zero-init FiLM must reproduce the deterministic UNet"
    assert torch.allclose(ens(x, latent=z1), ens(x, latent=z2), atol=1e-6)
    for m in ens.modules():
        if hasattr(m, "noise_affine"):
            torch.nn.init.normal_(m.noise_affine.weight, std=0.1)
    assert not torch.allclose(ens(x, latent=z1), ens(x, latent=z2)), "latent must change the output"
# gradient reaches the FiLM weights from zero init
ens2 = Unet(variables=["a", "b", "c"], n_input_steps=T, hidden_channels=8, ch_mults=[1, 2], n_blocks=1, latent_dim=5)
ens2(x, latent=z1).square().mean().backward()
assert ens2.middle.res1.noise_affine.weight.grad.abs().sum() > 0
print("unet latent ok; new tensors:", len(res.missing_keys))

# 3. module hparams are jsonargparse-friendly (explicit signature) and has the expected defaults
import inspect
sig = inspect.signature(crps_mod.BoundaryForcingCRPSModule.__init__)
assert {"n_members", "n_members_eval", "latent_dim", "crps_alpha", "init_from_ckpt"} <= set(sig.parameters)
assert not any(p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) for p in sig.parameters.values())
defaults = {k: v.default for k, v in sig.parameters.items()}
assert defaults["member_checkpointing"] is False and defaults["tw_weight"] == 0.0 and defaults["tw_vars"] == ["TMP"]
assert defaults["tw_threshold_path"] == "" and defaults["ms_scales"] == [] and defaults["ms_weight"] == 0.0
assert defaults["heat_thresholds_c"] == [40.0, 45.0]
print("module signature ok")

# 4. threshold-weighted CRPS: == CRPS of max(., t) inputs, <= CRPS, 0 when everything is below t
lat4 = torch.linspace(6, 36, 4)
t = torch.rand(4, 4) - 0.5
tw = lat_weighted_twcrps(pred.unsqueeze(2), y.unsqueeze(1), t, vars=["a", "b"], lat=lat4, alpha=1.0, postfix="_x")
assert set(tw) == {"twcrps_a_x", "twcrps_b_x", "twcrps_agg_x"}
ref = lat_weighted_crps(torch.maximum(pred, t).unsqueeze(2), torch.maximum(y, t).unsqueeze(1), vars=["a", "b"], lat=lat4, alpha=1.0, postfix="_x")
assert torch.allclose(tw["twcrps_agg_x"], ref["crps_agg_x"])
assert tw["twcrps_agg_x"] <= d["crps_agg_x"] + 1e-7
below = lat_weighted_twcrps(pred.unsqueeze(2), y.unsqueeze(1), torch.full((4, 4), 100.0), vars=["a", "b"], lat=lat4, alpha=1.0)
assert below["twcrps_agg"].abs() < 1e-7
# scalar threshold far below everything -> plain CRPS
same_as_crps = lat_weighted_twcrps(pred.unsqueeze(2), y.unsqueeze(1), -100.0, vars=["a", "b"], lat=lat4, alpha=1.0, postfix="_x")
assert torch.allclose(same_as_crps["twcrps_agg_x"], d["crps_agg_x"], atol=1e-6)
print("twcrps ok")

# 5. multi-scale CRPS: constant field is preserved by pooling; identical members -> pooled MAE; scale 1 skipped
lat8 = torch.linspace(6, 36, 8)
const = torch.full((2, 3, 1, 1, 8, 8), 1.5)
ms = multiscale_crps(const, torch.zeros(2, 1, 1, 8, 8), ["a"], lat8, scales=[1, 2, 4], alpha=1.0)
assert set(ms) == {"crps_agg_s2", "crps_agg_s4"}, ms.keys()
assert all(torch.allclose(v, torch.tensor(1.5), atol=1e-6) for v in ms.values()), ms
mem = torch.randn(2, 1, 1, 2, 8, 8).repeat(1, 3, 1, 1, 1, 1)
obs = torch.randn(2, 1, 2, 8, 8)
ms2 = multiscale_crps(mem, obs, ["a", "b"], lat8, scales=[2], alpha=1.0)
pool = lambda x: torch.nn.functional.avg_pool2d(x.reshape(-1, 1, 8, 8), 2).reshape(*x.shape[:-2], 4, 4)
w = torch.cos(torch.deg2rad(lat8)); w = w / w.mean(); w = torch.nn.functional.avg_pool1d(w.view(1, 1, -1), 2).view(1, 1, 1, 4, 1)
mae = ((pool(mem[:, 0]) - pool(obs)).abs() * w).mean()
assert torch.allclose(ms2["crps_agg_s2"], mae, atol=1e-6), (ms2, mae)
assert multiscale_crps(mem, obs, ["a", "b"], lat8, scales=[1], alpha=1.0) == {}
print("multiscale crps ok")

# 6. member_checkpointing: identical loss and gradients on a tiny UNet with a stub trainer/datamodule
from types import SimpleNamespace
class DM:
    lat = torch.linspace(6, 36, 16)
    hparams = SimpleNamespace(lead_time=6)
    normalize = staticmethod(lambda x: (x - 0.5) / 2.0)
    denormalize = staticmethod(lambda x: x * 2.0 + 0.5)
    normalize_diff = staticmethod(lambda x: x / 3.0)
    denormalize_diff = staticmethod(lambda x: x * 3.0)
def make_module(**kw):
    net = Unet(variables=["TMP", "b"], n_input_steps=2, hidden_channels=8, ch_mults=[1, 2], n_blocks=1, latent_dim=4)
    for m in net.modules():
        if hasattr(m, "noise_affine"):
            torch.nn.init.normal_(m.noise_affine.weight, std=0.1)
    mod = crps_mod.BoundaryForcingCRPSModule(net=net, img_size=[16, 16], boundary_pixels=2, variables=["TMP", "b"],
                                             vars_to_log=["TMP"], lr=1e-3, latent_dim=4, n_members=3, **kw)
    mod._trainer = SimpleNamespace(datamodule=DM(), barebones=True)  # barebones: self.log is a no-op
    return mod
torch.manual_seed(1)
mod = make_module()
batch = (torch.randn(2, 2, 2, 16, 16), torch.randn(2, 2, 2, 16, 16))  # (B=2,T=2,C=2,H,W), (B,N=2,C,H,W)
def loss_and_grads(mod):
    mod.zero_grad(set_to_none=True)
    torch.manual_seed(123)
    loss = mod.training_step(batch, 0)
    loss.backward()
    return loss.detach(), [p.grad.clone() for p in mod.parameters()]
l_plain, g_plain = loss_and_grads(mod)
mod.hparams.member_checkpointing = True
l_ckpt, g_ckpt = loss_and_grads(mod)
assert torch.allclose(l_plain, l_ckpt, atol=1e-6), (l_plain, l_ckpt)
assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(g_plain, g_ckpt)), "checkpointed gradients differ"
assert any(g.abs().sum() > 0 for g in g_ckpt)
print("member_checkpointing ok", l_plain.item())

# 7. optional loss terms change the loss and stay finite; twCRPS eval metrics and Brier names appear
import os, tempfile, numpy as np
npz = os.path.join(tempfile.mkdtemp(), "tmp_quantiles_train.npz")
np.savez(npz, q95_norm=np.full((16, 16), 0.3, np.float32), q95_K=np.full((16, 16), 1.1, np.float32),
         q99_norm=np.full((16, 16), 0.6, np.float32), q99_K=np.full((16, 16), 1.7, np.float32), var="TMP")
torch.manual_seed(1)
mod2 = make_module(tw_weight=0.5, tw_threshold_path=npz, ms_scales=[1, 2, 4], ms_weight=0.25)
mod2.setup("fit")
assert mod2.tw_q95_norm.shape == (16, 16)
l2, _ = loss_and_grads(mod2)
assert torch.isfinite(l2) and l2 > l_plain, (l2, l_plain)  # extra terms are non-negative CRPS values
try:
    make_module(tw_weight=0.5, tw_threshold_path="/nonexistent.npz").setup("fit"); raise AssertionError("expected FileNotFoundError")
except FileNotFoundError:
    pass
try:
    make_module(tw_weight=0.5); raise AssertionError("expected ValueError")
except ValueError:
    pass
logged = {}
mod2.log_dict = lambda d, **kw: logged.update(d)
mod2.evaluate_step(batch, 0, "val")
for k in ["val/crps_agg", "val/w_mse_agg", "val/crps_TMP_006h", "val/ssr_TMP_012h", "val/w_rmse_TMP_006h",
          "val/twcrps_TMP_006h", "val/twcrps_TMP_012h", "val/brier_TMP_gt40_006h", "val/obs_freq_TMP_gt45_012h"]:
    assert k in logged, (k, sorted(logged))
assert "val/twcrps_agg_006h" not in logged and "val/twcrps_b_006h" not in logged
# Brier sanity: perfect sharp forecast -> 0; all members on the wrong side -> 1 * (lat-weight mean = 1)
yb = torch.randn(2, 4, 4)
pb = yb.unsqueeze(1).repeat(1, 5, 1, 1)
b0, f0 = lat_weighted_brier(pb, yb, 0.0, lat4)
assert b0.abs() < 1e-7 and torch.allclose(f0, ((yb > 0).float() * (torch.cos(torch.deg2rad(lat4)) / torch.cos(torch.deg2rad(lat4)).mean())[None, :, None]).mean())
b1, _ = lat_weighted_brier(torch.full((2, 5, 4, 4), 10.0), torch.full((2, 4, 4), -10.0), 0.0, lat4)
assert torch.allclose(b1, torch.tensor(1.0), atol=1e-6), b1
assert 0 <= lat_weighted_brier(torch.randn(2, 5, 4, 4), yb, 0.0, lat4)[0] <= 1
print("optional terms, eval metrics and brier ok")
print("ALL OK")
