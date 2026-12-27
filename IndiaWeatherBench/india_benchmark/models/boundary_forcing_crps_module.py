from typing import List
import os
import numpy as np
import torch
from torch.utils.checkpoint import checkpoint
from lightning.pytorch.utilities import rank_zero_info
from india_benchmark.models.boundary_forcing_module import BoundaryForcingModule
from india_benchmark.utils.forecast_metrics import (
    lat_weighted_mse, lat_weighted_rmse, lat_weighted_crps, lat_weighted_ssr,
    lat_weighted_twcrps, multiscale_crps, lat_weighted_brier,
)


class BoundaryForcingCRPSModule(BoundaryForcingModule):
    """Ensemble version of BoundaryForcingModule trained with the (almost) fair CRPS.

    Every member runs the same UNet, conditioned through FiLM in each residual block on a latent
    noise vector z ~ N(0, I) that is drawn per member and per autoregressive step (AIFS-CRPS,
    Lang et al. 2024; CRPS-LAM, 2025; FGN, Alet et al. 2025). The deterministic UNet weights can be
    initialised from a trained BoundaryForcingModule checkpoint (`init_from_ckpt`); because the FiLM
    layers are zero-initialised the members start as exact copies of that model and the CRPS spread
    term pulls them apart during fine-tuning.

    Logged metrics: train/crps_agg (loss, normalized units), train/w_mse_agg (ensemble mean),
    val|test/crps_agg (normalized, mean over rollout steps and variables; checkpoint monitor) and
    w_mse_agg (ensemble mean, same scale as the deterministic module's val/w_mse_agg),
    and per lead time in physical units: w_rmse_<var> (ensemble mean), crps_<var>, ssr_<var>,
    brier_<var>_gt<thr>, obs_freq_<var>_gt<thr> (heat exceedance, TMP only) and, when the quantile
    file exists, twcrps_<var> (threshold-weighted CRPS above the per-pixel 95th percentile).

    Default-off options: member_checkpointing (activation checkpointing per member, exact),
    tw_weight (threshold-weighted CRPS loss term on the heat tail, needs tw_threshold_path),
    ms_scales/ms_weight (multi-scale CRPS term on average-pooled fields). With all of them off the
    loss is exactly the (almost) fair CRPS as before.
    """

    def __init__(
        self,
        net: torch.nn.Module,
        img_size: List[int],
        boundary_pixels: int,
        variables: List[str],
        vars_to_log: List[str],
        lr: float,
        beta_1: float = 0.9,
        beta_2: float = 0.99,
        weight_decay: float = 1e-5,
        warmup_epochs: int = 10,
        max_epochs: int = 100,
        warmup_start_lr: float = 1e-8,
        eta_min: float = 1e-8,
        ema_decay: float = 0.999,
        # ensemble hparams
        n_members: int = 4,
        n_members_eval: int = 8,
        latent_dim: int = 32,
        crps_alpha: float = 0.95,
        init_from_ckpt: str = "",
        # memory: run the members one at a time inside torch.utils.checkpoint during training
        member_checkpointing: bool = False,
        # threshold-weighted CRPS (heat tail), threshold = per-pixel q95 of TMP from tw_threshold_path
        tw_weight: float = 0.0,
        tw_vars: List[str] = ["TMP"],
        tw_threshold_path: str = "",
        # multi-scale CRPS on average-pooled fields (scale 1 = base term, never duplicated)
        ms_scales: List[int] = [],
        ms_weight: float = 0.0,
        # heat exceedance Brier scores (degrees Celsius), evaluation only
        heat_thresholds_c: List[float] = [40.0, 45.0],
        # evaluation memory: run members through the net in chunks of this size (0 = all at once)
        eval_member_chunk: int = 0,
        rollout_checkpointing: bool = False,
    ):
        super().__init__(
            net=net, img_size=img_size, boundary_pixels=boundary_pixels, variables=variables,
            vars_to_log=vars_to_log, lr=lr, beta_1=beta_1, beta_2=beta_2, weight_decay=weight_decay,
            warmup_epochs=warmup_epochs, max_epochs=max_epochs, warmup_start_lr=warmup_start_lr,
            eta_min=eta_min, ema_decay=ema_decay, init_from_ckpt=init_from_ckpt,
            rollout_checkpointing=rollout_checkpointing,
        )
        self.save_hyperparameters(ignore=["net"])
        assert n_members >= 2 and n_members_eval >= 2, "CRPS needs at least 2 ensemble members"
        assert 0.0 <= crps_alpha <= 1.0, "crps_alpha in [0, 1]"
        assert getattr(net, "latent_dim", 0) == latent_dim, (
            f"net.latent_dim={getattr(net, 'latent_dim', 0)} must equal model.latent_dim={latent_dim}"
        )
        if tw_weight > 0 and not tw_threshold_path:
            raise ValueError("tw_weight > 0 needs tw_threshold_path (.npz with q95_norm/q95_K)")
        missing = [v for v in tw_vars if v not in variables]
        assert not missing, f"tw_vars {missing} not in variables"
        self._tw_loaded = None  # None = not tried yet, then True/False

    # ---------------------------------------------------------------- heat-tail thresholds
    def setup(self, stage=None):
        self._load_thresholds()  # fail early if tw_weight > 0 and the quantile file is missing

    def _load_thresholds(self):
        """Lazily load the per-pixel TMP quantiles (.npz, keys q95_norm / q95_K, (H, W) float32)
        into non-persistent buffers. Returns True when available."""
        if self._tw_loaded is None:
            path = self.hparams.tw_threshold_path
            self._tw_loaded = bool(path) and os.path.exists(path)
            if self._tw_loaded:
                q = np.load(path)
                for key in ("q95_norm", "q95_K"):
                    self.register_buffer(f"tw_{key}", torch.as_tensor(q[key], dtype=torch.float32,
                                                                       device=self.device), persistent=False)
                rank_zero_info(f"Loaded heat-tail thresholds {path} (var={q['var']})")
        if self.hparams.tw_weight > 0 and not self._tw_loaded:
            raise FileNotFoundError(
                f"tw_weight={self.hparams.tw_weight} > 0 but tw_threshold_path="
                f"'{self.hparams.tw_threshold_path}' does not exist"
            )
        return self._tw_loaded

    def predict_step(self, prev_states, latent):
        """One step for a batch of members. prev_states: (B*M, T, C, H, W), latent: (B*M, latent_dim)."""
        pred_delta = self.net(prev_states, latent=latent)  # (B*M, C, H, W), normalized tendency
        dm = self.trainer.datamodule
        new_state = dm.denormalize_diff(pred_delta) + dm.denormalize(prev_states[:, -1])
        return dm.normalize(new_state)

    def unroll_members(self, init_states, true_states, n_members):
        """Autoregressive rollout of M members with boundary forcing.
        Yields (step, pred) with pred: (B, M, C, H, W) normalized. A generator so that evaluation
        over long rollouts does not keep every step in memory.
        With member_checkpointing (training only) each member's forward runs in its own
        torch.utils.checkpoint segment, so only one member's activations are alive at a time during
        backward. The net is per-sample (GroupNorm), so this is exact.
        """
        B = init_states.shape[0]
        M = n_members
        init = init_states.repeat_interleave(M, dim=0)  # (B*M, T, C, H, W); member index is minor
        truth = true_states.repeat_interleave(M, dim=0)  # (B*M, N, C, H, W)
        ckpt = self.hparams.member_checkpointing and torch.is_grad_enabled()
        chunk = self.hparams.get("eval_member_chunk", 0)
        for i in range(true_states.shape[1]):
            z = torch.randn(B * M, self.hparams.latent_dim, device=init.device, dtype=init.dtype)
            if ckpt:
                pred = torch.stack(
                    [checkpoint(self.predict_step, init[m::M], z[m::M], use_reentrant=False) for m in range(M)],
                    dim=1,
                ).flatten(0, 1)  # back to (B*M, C, H, W), member minor
            elif chunk and M > chunk and not torch.is_grad_enabled():
                # evaluation: members in chunks so B*M samples never go through the net at once
                init_v, z_v = init.unflatten(0, (B, M)), z.unflatten(0, (B, M))
                pred = torch.cat(
                    [self.predict_step(init_v[:, j:j + chunk].flatten(0, 1), z_v[:, j:j + chunk].flatten(0, 1))
                     .unflatten(0, (B, -1)) for j in range(0, M, chunk)],
                    dim=1,
                ).flatten(0, 1)
            else:
                pred = self.predict_step(init, z)
            new_state = self.boundary_mask * truth[:, i] + self.interior_mask * pred
            yield i, new_state.unflatten(0, (B, M))
            init = torch.cat([init[:, 1:], new_state.unsqueeze(1)], dim=1)

    def training_step(self, batch, batch_idx):
        init_states, true_states = batch
        hp = self.hparams
        preds = torch.stack(
            [p for _, p in self.unroll_members(init_states, true_states, hp.n_members)], dim=2
        )  # (B, M, N, C, H, W)
        lat = self.trainer.datamodule.lat
        crps_dict = lat_weighted_crps(preds, true_states, vars=hp.variables, lat=lat, alpha=hp.crps_alpha)
        loss = crps_dict["crps_agg"]
        logs = {"train/crps_agg": loss.item()}
        if hp.tw_weight > 0:
            self._load_thresholds()
            idx = [hp.variables.index(v) for v in hp.tw_vars]
            tw = lat_weighted_twcrps(
                preds[:, :, :, idx], true_states[:, :, idx], self.tw_q95_norm,
                vars=hp.tw_vars, lat=lat, alpha=hp.crps_alpha,
            )["twcrps_agg"]  # mean over tw_vars
            loss = loss + hp.tw_weight * tw
            logs["train/twcrps_agg"] = tw.item()
        ms_scales = [s for s in hp.ms_scales if s > 1]
        if hp.ms_weight > 0 and ms_scales:
            ms = multiscale_crps(preds, true_states, hp.variables, lat, ms_scales, alpha=hp.crps_alpha)
            ms_mean = sum(ms.values()) / len(ms)
            loss = loss + hp.ms_weight * ms_mean
            logs["train/ms_crps_agg"] = ms_mean.item()
        with torch.no_grad():
            mse = lat_weighted_mse(preds.mean(dim=1), true_states, vars=hp.variables, lat=lat)
        logs["train/w_mse_agg"] = mse["w_mse_agg"].item()
        if len(logs) > 2:
            logs["train/loss"] = loss.item()
        self.log_dict(
            logs, prog_bar=True, on_step=True, on_epoch=False, sync_dist=True, batch_size=init_states.shape[0],
        )
        return loss

    def evaluate_step(self, batch, batch_idx, split):
        init_states, true_states = batch
        dm = self.trainer.datamodule
        variables = self.hparams.variables
        chosen = self.hparams.vars_to_log or variables
        lead = dm.hparams.lead_time
        n_steps = true_states.shape[1]
        tmp_idx = variables.index("TMP") if "TMP" in variables else None
        has_tw = self._load_thresholds()
        out, mse_agg, crps_agg = {}, 0.0, 0.0
        for step, pred in self.unroll_members(init_states, true_states, self.hparams.n_members_eval):
            target = true_states[:, step]  # (B, C, H, W)
            # normalized units. Summed over rollout steps on purpose: upstream lat_weighted_mse on the
            # stacked (B, N, ...) rollout sums over N (and divides by V), so this matches the
            # deterministic runs' val/w_mse_agg exactly and the two can be compared directly.
            mse_agg = mse_agg + lat_weighted_mse(
                pred.mean(dim=1).unsqueeze(1), target.unsqueeze(1), vars=variables, lat=dm.lat
            )["w_mse_agg"]
            crps_agg = crps_agg + lat_weighted_crps(
                pred.unsqueeze(2), target.unsqueeze(1), vars=variables, lat=dm.lat, alpha=1.0
            )["crps_agg"] / n_steps
            # physical units per lead time
            p = dm.denormalize(pred.flatten(0, 1)).unflatten(0, pred.shape[:2]).unsqueeze(2)  # (B, M, 1, C, H, W)
            t = dm.denormalize(target).unsqueeze(1)  # (B, 1, C, H, W)
            postfix = f"_{lead * (step + 1):03d}h"
            out.update(lat_weighted_rmse(p.mean(dim=1), t, vars=variables, lat=dm.lat, chosen_vars=chosen, postfix=postfix))
            crps_step = lat_weighted_crps(p, t, vars=variables, lat=dm.lat, alpha=1.0, chosen_vars=chosen, postfix=postfix)
            crps_step.pop(f"crps_agg{postfix}")
            out.update(crps_step)
            out.update(lat_weighted_ssr(p, t, vars=variables, lat=dm.lat, chosen_vars=chosen, postfix=postfix))
            if has_tw:
                idx = [variables.index(v) for v in self.hparams.tw_vars]
                tw = lat_weighted_twcrps(p[:, :, :, idx], t[:, :, idx], self.tw_q95_K, vars=self.hparams.tw_vars,
                                         lat=dm.lat, alpha=1.0, postfix=postfix)
                tw.pop(f"twcrps_agg{postfix}")
                out.update(tw)
            if tmp_idx is not None:
                for thr_c in self.hparams.heat_thresholds_c:
                    brier, freq = lat_weighted_brier(p[:, :, 0, tmp_idx], t[:, 0, tmp_idx], thr_c + 273.15, dm.lat)
                    out[f"brier_TMP_gt{thr_c:g}{postfix}"] = brier
                    out[f"obs_freq_TMP_gt{thr_c:g}{postfix}"] = freq
        out["w_mse_agg"] = mse_agg
        out["crps_agg"] = crps_agg
        out = {f"{split}/{k}": (v.item() if torch.is_tensor(v) else v) for k, v in out.items()}
        bar = {k for k in out if k.endswith(("/crps_agg", "/w_mse_agg", "/crps_TMP_006h", "/ssr_TMP_006h", "/w_rmse_TMP_006h"))}
        self.log_dict({k: v for k, v in out.items() if k in bar}, prog_bar=True, on_step=False, on_epoch=True,
                      sync_dist=True, batch_size=init_states.shape[0])
        self.log_dict({k: v for k, v in out.items() if k not in bar}, prog_bar=False, on_step=False, on_epoch=True,
                      sync_dist=True, batch_size=init_states.shape[0])
