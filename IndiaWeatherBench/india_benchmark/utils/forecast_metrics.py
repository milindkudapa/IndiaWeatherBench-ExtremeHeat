import torch


def lat_weighted_mse(pred, y, vars, lat, weighted=False, weight_dict=None, postfix=""):
    """Latitude weighted mean squared error

    Allows to weight the loss by the cosine of the latitude to account for gridding differences at equator vs. poles.

    Args:
        y: [B, N, V, H, W]
        pred: [B, N, V, H, W]
        vars: list of variable names
        lat: H
    """

    error = (pred - y) ** 2  # [B, N, V, H, W]
    dtype, device = error.dtype, error.device

    # lattitude weights
    w_lat = torch.cos(torch.deg2rad(lat))
    w_lat = w_lat / w_lat.mean()  # (H, )
    w_lat = w_lat[None, None, :, None].to(dtype=dtype, device=device)  # (1, 1, H, 1)

    loss_dict = {}
    for i, var in enumerate(vars):
        loss_dict[f"w_mse_{var}{postfix}"] = (error[:, :, i] * w_lat).mean()
        
    if weighted:
        weights = torch.Tensor([weight_dict[var] for var in vars]).to(device=device).view(1, -1, 1, 1)
        weights = weights / weights.sum()
    else:
        weights = torch.ones(len(vars)).to(device=device).view(1, -1, 1, 1) / len(vars)
    
    loss_dict[f"w_mse_agg{postfix}"] = (error * w_lat.unsqueeze(1) * weights).sum(dim=1).mean()

    return loss_dict


def lat_weighted_rmse(pred, y, vars, lat, chosen_vars=None, postfix=""):
    """Latitude weighted root mean squared error

    Args:
        y: [B, N, V, H, W]
        pred: [B, N, V, H, W]
        vars: list of variable names
        lat: H
    """

    error = (pred - y) ** 2  # [B, N, V, H, W]
    dtype, device = error.dtype, error.device

    # lattitude weights
    w_lat = torch.cos(torch.deg2rad(lat))
    w_lat = w_lat / w_lat.mean()  # (H, )
    w_lat = w_lat[None, None, :, None].to(dtype=dtype, device=device)  # (1, 1, H, 1)
    chosen_vars = chosen_vars or vars

    loss_dict = {}
    with torch.no_grad():
        for i, var in enumerate(vars):
            if var in chosen_vars:
                loss_dict[f"w_rmse_{var}{postfix}"] = torch.mean(
                    torch.sqrt(torch.mean(error[:, :, i] * w_lat, dim=(-2, -1)))
                )

    return loss_dict

# def lat_weighted_crps(pred: torch.Tensor, y: torch.Tensor, vars, lat, chosen_vars=None, postfix=""):
#     assert len(pred.shape) == len(y.shape) + 1
#     # pred: [B, N, V, H, W] because there are N ensemble members
#     # y: [B, V, H, W]
    
#     H, N = pred.shape[-2], pred.shape[1]
    
#     # lattitude weights
#     w_lat = np.cos(np.deg2rad(lat))
#     w_lat = w_lat / w_lat.mean()
#     w_lat = torch.from_numpy(w_lat).to(dtype=pred.dtype, device=pred.device) # (H, )    
    
#     def crps_var(pred_var: torch.Tensor, y_var: torch.Tensor):
#         # pred_var: [B, N, H, W]
#         # y: [B, H, W]
#         # first term: prediction errors
#         with torch.no_grad():
#             error_term = torch.abs(pred_var - y_var.unsqueeze(1)) # [B, N, H, W]
#             error_term = error_term * w_lat.view(1, 1, H, 1) # [B, N, H, W]
#             error_term = torch.mean(error_term)
        
#         # second term: ensemble spread
#         with torch.no_grad():
#             spread_term = torch.abs(pred_var.unsqueeze(2) - pred_var.unsqueeze(1)) # [B, N, N, H, W]
#             spread_term = spread_term * w_lat.view(1, 1, 1, H, 1) # [B, N, N, H, W]
#             spread_term = spread_term.mean(dim=(-2, -1)) # [B, N, N]
#             spread_term = spread_term.sum(dim=(1, 2)) / (2 * N * (N - 1)) # [B]
#             spread_term = spread_term.mean()
            
#         return error_term - spread_term
    
#     chosen_vars = chosen_vars or vars
#     loss_dict = {}
#     for i, var in enumerate(vars):
#         if var in chosen_vars:
#             loss_dict[f"w_crps_{var}{postfix}"] = crps_var(pred[:, :, i], y[:, i])
        
#     return loss_dict

# def lat_weighted_spread_skill_ratio(pred: torch.Tensor, y: torch.Tensor, vars, lat, chosen_vars=None, postfix=""):
#     assert len(pred.shape) == len(y.shape) + 1
#     # pred: [B, N, V, H, W] because there are N ensemble members
#     # y: [B, V, H, W]
#     rmse_dict = lat_weighted_rmse(pred.mean(dim=1), y, vars, lat, chosen_vars)
    
#     H = pred.shape[-2]
    
#     # lattitude weights
#     w_lat = np.cos(np.deg2rad(lat))
#     w_lat = w_lat / w_lat.mean()
#     w_lat = torch.from_numpy(w_lat).to(dtype=pred.dtype, device=pred.device) # (H, )    
    
#     var = torch.var(pred, dim=1) # [B, V, H, W]
#     var = var * w_lat.view(1, 1, H, 1) # [B, V, H, W]
#     spread = var.mean(dim=(-2, -1)).sqrt().mean(dim=0) # [V]
    
#     chosen_vars = chosen_vars or vars
#     loss_dict = {}
#     for i, variable in enumerate(vars):
#         if variable in chosen_vars:
#             loss_dict[f"w_ssr_{variable}{postfix}"] = spread[i] / rmse_dict[f"w_rmse_{variable}"]
        
#     return loss_dict

# def lat_weighted_acc(pred, y, vars, lat, clim):
#     """
#     y: [B, V, H, W]
#     pred: [B V, H, W]
#     vars: list of variable names
#     lat: H
#     """

#     # lattitude weights
#     w_lat = np.cos(np.deg2rad(lat))
#     w_lat = w_lat / w_lat.mean()  # (H, )
#     w_lat = torch.from_numpy(w_lat).unsqueeze(0).unsqueeze(-1).to(dtype=pred.dtype, device=pred.device)  # [1, H, 1]

#     # clim = torch.mean(y, dim=(0, 1), keepdim=True)
#     clim = clim.to(device=y.device).unsqueeze(0)
#     pred = pred - clim
#     y = y - clim
#     loss_dict = {}

#     with torch.no_grad():
#         for i, var in enumerate(vars):
#             pred_prime = pred[:, i] - torch.mean(pred[:, i])
#             y_prime = y[:, i] - torch.mean(y[:, i])
#             loss_dict[f"acc_{var}"] = torch.sum(w_lat * pred_prime * y_prime) / torch.sqrt(
#                 torch.sum(w_lat * pred_prime**2) * torch.sum(w_lat * y_prime**2)
#             )

#     return loss_dict

# ---------------------------------------------------------------------------------------------
# Ensemble metrics (added for the CRPS-trained ensemble model, boundary_forcing_crps_module.py)
# ---------------------------------------------------------------------------------------------

def _lat_weights(lat, dtype, device):
    w_lat = torch.cos(torch.deg2rad(lat))
    w_lat = w_lat / w_lat.mean()  # (H,)
    return w_lat.to(dtype=dtype, device=device)


def crps_ensemble(pred, y, alpha=1.0):
    """Pointwise ensemble CRPS, members along dim 1. Differentiable.

    pred: [B, M, ...], y: [B, ...]  ->  [B, ...]
    alpha=1: fair CRPS (Ferro 2014):      mean_i|x_i-y| - 1/(M(M-1)) sum_{i<j}|x_i-x_j|
    alpha=0: standard (biased) estimator: mean_i|x_i-y| - 1/M^2     sum_{i<j}|x_i-x_j|
    0<alpha<1: linear interpolation ("almost fair" CRPS, Lang et al. 2024, AIFS-CRPS).
    The pair sum uses the sorted identity sum_{i<j}|x_i-x_j| = sum_k (2k-M-1) x_(k), k=1..M.
    Computed in float32 regardless of autocast.
    """
    pred = pred.float()
    y = y.float()
    M = pred.shape[1]
    skill = (pred - y.unsqueeze(1)).abs().mean(dim=1)
    if M == 1:
        return skill
    xs, _ = torch.sort(pred, dim=1)
    k = torch.arange(1, M + 1, device=pred.device, dtype=pred.dtype)
    k = k.view(1, M, *([1] * (pred.dim() - 2)))
    pair_sum = ((2 * k - M - 1) * xs).sum(dim=1)  # sum_{i<j} |x_i - x_j|
    coef = alpha / (M * (M - 1)) + (1.0 - alpha) / (M * M)
    return skill - coef * pair_sum


def lat_weighted_crps(pred, y, vars, lat, alpha=1.0, chosen_vars=None, postfix=""):
    """Latitude weighted ensemble CRPS, same conventions as lat_weighted_mse.

    pred: [B, M, N, V, H, W] (M ensemble members), y: [B, N, V, H, W]
    Returns crps_<var><postfix> for chosen vars and crps_agg<postfix> (uniform variable weights).
    """
    crps = crps_ensemble(pred, y, alpha)  # [B, N, V, H, W]
    w_lat = _lat_weights(lat, crps.dtype, crps.device)[None, None, :, None]  # (1, 1, H, 1)
    chosen_vars = chosen_vars or vars
    loss_dict = {}
    for i, var in enumerate(vars):
        if var in chosen_vars:
            loss_dict[f"crps_{var}{postfix}"] = (crps[:, :, i] * w_lat).mean()
    loss_dict[f"crps_agg{postfix}"] = (crps * w_lat.unsqueeze(1)).mean()
    return loss_dict


def lat_weighted_ssr(pred, y, vars, lat, chosen_vars=None, postfix=""):
    """Spread-skill ratio per variable: sqrt(mean lat-weighted unbiased ensemble variance) divided
    by the RMSE of the ensemble mean. ~1 means a calibrated ensemble.

    pred: [B, M, N, V, H, W], y: [B, N, V, H, W]
    """
    with torch.no_grad():
        pred = pred.float()
        y = y.float()
        w_lat = _lat_weights(lat, pred.dtype, pred.device)[None, None, :, None]
        var = pred.var(dim=1, unbiased=True)  # [B, N, V, H, W]
        err = (pred.mean(dim=1) - y) ** 2
        chosen_vars = chosen_vars or vars
        loss_dict = {}
        for i, v in enumerate(vars):
            if v in chosen_vars:
                spread = (var[:, :, i] * w_lat).mean().sqrt()
                skill = (err[:, :, i] * w_lat).mean().sqrt()
                loss_dict[f"ssr_{v}{postfix}"] = spread / skill.clamp_min(1e-12)
        return loss_dict


# ---------------------------------------------------------------------------------------------
# Heat-tail and multi-scale extensions of the ensemble CRPS (default-off options of the CRPS module)
# ---------------------------------------------------------------------------------------------

def lat_weighted_twcrps(pred, y, threshold, vars, lat, alpha=1.0, chosen_vars=None, postfix=""):
    """Threshold-weighted CRPS (Gneiting & Ranjan 2011) with the chaining function v(x) = max(x, t):
    the CRPS of the transformed members and observation, which only scores the part of the
    distribution above t (the heat tail). Same layout and keys as lat_weighted_crps, prefixed
    'twcrps_'. threshold: scalar or (H, W) tensor in the units of pred/y.
    """
    t = torch.as_tensor(threshold, dtype=pred.dtype, device=pred.device)
    d = lat_weighted_crps(torch.maximum(pred, t), torch.maximum(y, t), vars, lat, alpha, chosen_vars, postfix)
    return {"tw" + k: v for k, v in d.items()}


def _pool_hw(x, s):
    """Average-pool the trailing (H, W) dims of x with kernel = stride = s."""
    lead = x.shape[:-2]
    return torch.nn.functional.avg_pool2d(x.reshape(-1, 1, *x.shape[-2:]), s).reshape(*lead, -1, x.shape[-1] // s)


def multiscale_crps(pred, y, vars, lat, scales, alpha=1.0):
    """Lat-weighted ensemble CRPS of average-pooled fields (Lang, Leutbecher & Maciel 2025).
    pred: [B, M, N, V, H, W], y: [B, N, V, H, W]. Pools members, observation and the lat weights with
    kernel s for every s > 1 in scales (scale 1 is the base CRPS and is skipped).
    Returns {crps_agg_s<s>: value}.
    """
    out = {}
    w_lat = _lat_weights(lat, torch.float32, pred.device)
    for s in scales:
        if s <= 1:
            continue
        crps = crps_ensemble(_pool_hw(pred, s), _pool_hw(y, s), alpha)  # [B, N, V, H/s, W/s]
        w = torch.nn.functional.avg_pool1d(w_lat.view(1, 1, -1), s).view(1, 1, 1, -1, 1)
        out[f"crps_agg_s{s}"] = (crps * w).mean()
    return out


def lat_weighted_brier(pred, y, threshold, lat):
    """Brier score of the ensemble exceedance probability p = mean_m 1[x_m > thr] against
    1[y > thr], lat-weighted, plus the lat-weighted observed event frequency.
    pred: [B, M, H, W], y: [B, H, W] (physical units). Returns (brier, obs_freq) in float32."""
    with torch.no_grad():
        p = (pred.float() > threshold).float().mean(dim=1)
        o = (y.float() > threshold).float()
        w_lat = _lat_weights(lat, torch.float32, pred.device)[None, :, None]
        return ((p - o) ** 2 * w_lat).mean(), (o * w_lat).mean()
