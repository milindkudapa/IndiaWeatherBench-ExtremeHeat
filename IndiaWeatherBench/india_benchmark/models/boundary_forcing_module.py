from typing import List
import math
import torch
from lightning import LightningModule
from lightning.pytorch.utilities import rank_zero_info
from torch.utils.checkpoint import checkpoint
from india_benchmark.utils.forecast_metrics import lat_weighted_mse, lat_weighted_rmse
from india_benchmark.utils.lr_scheduler import LinearWarmupCosineAnnealingLR

class BoundaryForcingModule(LightningModule):
    """
    Generic auto-regressive weather model.
    Abstract class that can be extended.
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
        # optional: start from the net.* weights of a trained checkpoint (fine-tuning)
        init_from_ckpt: str = "",
        # optional: recompute each rollout step's activations in backward (multi-step training)
        rollout_checkpointing: bool = False,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["net"])
        self.net = net
        if init_from_ckpt:
            self.load_deterministic_weights(init_from_ckpt)

        boundary_mask = self.get_boundary_mask(img_size, boundary_pixels) # (h, w)
        self.register_buffer("boundary_mask", boundary_mask, persistent=False) # 1 for border
        self.register_buffer("interior_mask", 1.0 - boundary_mask, persistent=False)  # 1 for non-border
    
    def load_deterministic_weights(self, ckpt_path: str):
        """Load the `net.*` weights of a BoundaryForcingModule checkpoint. Only tensors that the net
        lists in `conditioning_param_keys` (ensemble latent/FiLM layers) may be missing. Harmless on
        resume: Lightning restores the full state afterwards."""
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)["state_dict"]
        net_sd = {k[len("net."):]: v for k, v in sd.items() if k.startswith("net.")}
        res = self.net.load_state_dict(net_sd, strict=False)
        new_keys = getattr(self.net, "conditioning_param_keys", ["map_latent.", ".noise_affine."])
        is_new = lambda k: any(s in k for s in new_keys)
        bad_missing = [k for k in res.missing_keys if not is_new(k)]
        if res.unexpected_keys or bad_missing:
            raise RuntimeError(
                f"init_from_ckpt={ckpt_path} does not match the net: "
                f"unexpected={list(res.unexpected_keys)[:5]} missing={bad_missing[:5]}"
            )
        rank_zero_info(
            f"Initialised {len(net_sd)} net tensors from {ckpt_path}; "
            f"{len(res.missing_keys)} conditioning tensors stay at their init"
        )

    def get_boundary_mask(self, img_size, boundary_pixels):
        # 1 for border, 0 for interior
        h, w = img_size
        mask = torch.zeros(h, w)
        mask[:boundary_pixels, :] = 1
        mask[-boundary_pixels:, :] = 1
        mask[:, :boundary_pixels] = 1
        mask[:, -boundary_pixels:] = 1
        return mask

    def predict_step(self, prev_states):
        """
        Step state one step ahead using prediction model, X_{t-H:t} -> X_t+1
        prev_states: (B, H, C, H, W)
        """
        pred_delta_mean = self.net(prev_states)  # (B, C, H, W)
        # Rescale with one-step difference statistics
        rescaled_delta_mean = self.trainer.datamodule.denormalize_diff(pred_delta_mean)
        rescaled_prev_state = self.trainer.datamodule.denormalize(prev_states[:, -1])
        new_state = rescaled_delta_mean + rescaled_prev_state
        new_state = self.trainer.datamodule.normalize(new_state)
        return new_state

    def unroll_prediction(self, init_states, true_states):
        """
        Roll out prediction taking multiple autoregressive steps with model
        init_states: (B, H, C, H, W)
        true_states: (B, pred_steps, C, H, W)
        """
        pred_steps = true_states.shape[1]
        prediction_list = []

        ckpt = self.hparams.get("rollout_checkpointing", False) and torch.is_grad_enabled()
        for i in range(pred_steps):
            if ckpt:  # exact: no dropout, per-sample norms; keeps one step's activations alive
                pred_state = checkpoint(self.predict_step, init_states, use_reentrant=False)
            else:
                pred_state = self.predict_step(init_states) # (B, C, H, W)
            # Overwrite border with true state
            border_state = true_states[:, i] # (B, C, H, W)
            new_state = self.boundary_mask * border_state + self.interior_mask * pred_state

            prediction_list.append(new_state)

            # Update conditioning states
            init_states = torch.cat([init_states[:, 1:], new_state.unsqueeze(1)], dim=1)

        prediction = torch.stack(prediction_list, dim=1)  # (B, pred_steps, C, H, W)

        return prediction

    def training_step(self, batch, batch_idx):
        """
        Train on single batch
        """
        init_states, true_states = batch
        prediction = self.unroll_prediction(init_states, true_states)  # (B, pred_steps, C, H, W)

        # Compute loss
        wmse_loss_dict = lat_weighted_mse(
            prediction, true_states,
            vars=self.hparams.variables,
            lat=self.trainer.datamodule.lat
        )
        loss = wmse_loss_dict["w_mse_agg"]

        self.log(
            "train/w_mse_agg",
            loss.item(),
            prog_bar=True,
            on_step=True,
            on_epoch=False,
            sync_dist=True,
            batch_size=batch[0].shape[0],
        )
        return loss

    def evaluate_step(self, batch, batch_idx, split):
        init_states, true_states = batch
        prediction = self.unroll_prediction(init_states, true_states)  # (B, pred_steps, C, H, W)
        variables = self.hparams.variables

        # Compute loss
        wmse_loss_dict = lat_weighted_mse(
            prediction, true_states,
            vars=variables,
            lat=self.trainer.datamodule.lat
        )
        wmse_loss = wmse_loss_dict["w_mse_agg"]
        loss_dict = {
            f"w_mse_agg": wmse_loss.item()
        }
        
        for step in range(true_states.shape[1]):
            denormalized_pred = self.trainer.datamodule.denormalize(prediction[:, step:step+1])
            denormalized_target = self.trainer.datamodule.denormalize(true_states[:, step:step+1])
            lead_time = self.trainer.datamodule.hparams.lead_time * (step + 1)
            wrmse_loss_dict = lat_weighted_rmse(
                denormalized_pred, denormalized_target,
                vars=variables,
                lat=self.trainer.datamodule.lat,
                chosen_vars=self.hparams.vars_to_log or variables,
                postfix=f"_{lead_time:03d}h",
            )
            loss_dict.update(wrmse_loss_dict)
        
        loss_dict = {f"{split}/{k}": v for k, v in loss_dict.items()}
        
        self.log_dict(
            loss_dict,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
            batch_size=batch[0].shape[0],
        )
    
    def validation_step(self, batch, batch_idx):
        self.evaluate_step(batch, batch_idx, split="val")

    def test_step(self, batch, batch_idx):
        """
        Run test on single batch
        """
        self.evaluate_step(batch, batch_idx, split="test")

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            betas=(self.hparams.beta_1, self.hparams.beta_2),
            weight_decay=1e-5
        )

        # Schedule lengths in *optimizer steps*. estimated_stepping_batches accounts for the DDP
        # world size, accumulate_grad_batches and limit_train_batches. The previous formula
        # len(train_dataloader()) / (num_devices * num_nodes) counted micro-batches and ignored
        # gradient accumulation, which made the schedule accumulate_grad_batches times too slow.
        total_steps = self.trainer.estimated_stepping_batches
        if not math.isfinite(total_steps):
            raise ValueError("configure_optimizers needs trainer.max_epochs (or max_steps) to size the LR schedule")
        total_steps = int(total_steps)
        n_epochs = self.trainer.max_epochs if (self.trainer.max_epochs or 0) > 0 else self.hparams.max_epochs
        steps_per_epoch = max(1, total_steps // max(1, n_epochs))
        warmup_steps = min(self.hparams.warmup_epochs * steps_per_epoch, max(total_steps - 1, 1))
        rank_zero_info(
            f"LR schedule: {steps_per_epoch} optimizer steps/epoch x {n_epochs} epochs = {total_steps} steps, "
            f"warmup {warmup_steps} steps, peak lr {self.hparams.lr} "
            f"(accumulate_grad_batches={getattr(self.trainer, 'accumulate_grad_batches', '?')}, "
            f"world_size={getattr(self.trainer, 'world_size', '?')})"
        )
        lr_scheduler = LinearWarmupCosineAnnealingLR(
            optimizer,
            warmup_steps,
            total_steps,
            self.hparams.warmup_start_lr,
            self.hparams.eta_min,
        )
        scheduler = {"scheduler": lr_scheduler, "interval": "step", "frequency": 1}
        return {"optimizer": optimizer, "lr_scheduler": scheduler}