"""Heat-focused evaluation of the 2019 TMP rollouts written by eval_heat.py (CPU, one lead at a time).

Reads eval/<run_tag>.h5 (complete files only), eval/obs_tmp.h5 and the train climatology, restricts
every model comparison to the init times all models share, and writes replication/results/heat2019.json,
heat2019.md and the figures in replication/results/figures/. Metrics per lead: lat-weighted TMP RMSE and
bias (full grid, land, NW heat belt on hot valid times), Brier score and skill vs the day-of-year
climatology at 40/42/45 C, deterministic contingency scores at 40/45 C (ensembles via their mean),
and a 72 h RMSE map; plus the late-May 2019 heat-wave case study.
"""
import argparse
import datetime as dt
import glob
import json
import os

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

EVAL = "/burg/glab/users/mck2199/IndiaWeatherBench/eval"
CLIM = "/burg/glab/users/mck2199/IndiaWeatherBench/stats/tmp_climatology_train.npz"
RES = "/burg-archive/home/mck2199/ML-Project/replication/results"
LAND_MASK_FILE = "/burg/glab/users/mck2199/IndiaWeatherBench/indibench_h5_full_land/test/2019-01-01_00.h5"
LOGGED = os.path.join(RES, "test2019_replication.json")  # logged Lightning test metrics of the same checkpoints
THR = [40, 42, 45]
LEADS_TAB = [6, 24, 72, 120]
# replication/results/paper_reference_numbers.md, TMP, boundary forcing, 6/24/72/120 h
PAPER_RMSE = {"UNet (paper)": [1.12, 1.43, 1.72, 1.95], "GraphCast (paper)": [0.95, 1.18, 1.47, 1.70],
              "Stormer (paper)": [1.03, 1.28, 1.57, 1.78]}
PAPER_CRPS = [0.50, 0.83, 1.09, 1.28]  # diffusion UNet
# fixed categorical order (dataviz reference palette); obs is black
STYLE = {"baseline": ("UNet det", "#2a78d6"), "gt": ("GT det", "#eb6834"), "crps_v2": ("UNet ens", "#1baf7a"),
         "gt_crps": ("GT ens", "#6250d6"), "era5land": ("UNet+land det", "#0f8f99"),
         "gt_era5land": ("GT+land det", "#c2397a"), "persistence": ("Persistence", "#eda100")}
CASE_INIT = "2019-05-24T12"
CASE_LEADS = [24, 48, 72, 96, 120]
SERIES = ("2019-05-20T00", "2019-06-05T18")


def parse_t(s):
    return dt.datetime.strptime(s, "%Y-%m-%dT%H")


def doy_hr(s):
    d = parse_t(s)
    return dt.date(2000, d.month, d.day).timetuple().tm_yday - 1, d.hour // 6


def wmean(x, wn):
    """x (N, H, W) with normalised weights wn (H, W): per-sample weighted mean (N,)."""
    return np.tensordot(x, wn, axes=([1, 2], [0, 1]))


def contingency(fe, oe):
    a, b, c = int((fe & oe).sum()), int((fe & ~oe).sum()), int((~fe & oe).sum())
    n = fe.size
    ar = (a + b) * (a + c) / n
    return {"hits": a, "false_alarms": b, "misses": c, "n": n,
            "pod": a / max(a + c, 1), "far": b / max(a + b, 1),
            "ets": (a - ar) / max(a + b + c - ar, 1e-9), "fbi": (a + b) / max(a + c, 1)}


def main():
    global EVAL, CLIM, RES
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--belt", type=float, nargs=4, default=[22, 32, 68, 80], metavar=("LAT0", "LAT1", "LON0", "LON1"))
    ap.add_argument("--hot-frac", type=float, default=0.25, help="belt land fraction > 40 C that makes a valid time hot")
    ap.add_argument("--files", nargs="*", help="model h5 files (default: every complete eval/*.h5)")
    ap.add_argument("--eval-dir", default=EVAL), ap.add_argument("--clim", default=CLIM), ap.add_argument("--res", default=RES)
    a = ap.parse_args()
    EVAL, CLIM, RES = a.eval_dir, a.clim, a.res
    figdir = os.path.join(RES, "figures")
    os.makedirs(figdir, exist_ok=True)

    # ------------------------------------------------------------------ observations
    with h5py.File(os.path.join(EVAL, "obs_tmp.h5"), "r") as f:
        O = f["tmp"][()]  # (T, H, W) int16 centi-C
        times = [t.decode() for t in f["time"][()]]
        lat, lon = f["lat"][()], f["lon"][()]
    # Land mask from the ERA5-Land sidecar (soil moisture > 0). The IMDAA LAND field has ~3,200 isolated interior
    # zeros (e.g. the Delhi pixel), which would punch holes into land-only scores and maps.
    with h5py.File(LAND_MASK_FILE, "r") as f:
        land = f["swvl1"][()] > 0
    tpos = {t: i for i, t in enumerate(times)}
    w_lat = np.cos(np.deg2rad(lat))[:, None] * np.ones_like(land, dtype=np.float64)
    belt = land & (lat[:, None] >= a.belt[0]) & (lat[:, None] <= a.belt[1]) & (lon[None, :] >= a.belt[2]) & (lon[None, :] <= a.belt[3])
    masks = {"all": np.ones_like(land), "land": land, "belt": belt}
    wn = {k: (w_lat * m / (w_lat * m).sum()).astype(np.float32) for k, m in masks.items()}  # float32 keeps tensordot from upcasting
    hot = (O[:, belt] > 4000).mean(axis=1) >= a.hot_frac  # per obs time
    obs_hot_frac_12 = float((O[2::4][:, land] > 4000).mean())
    print(f"obs: {len(times)} times, land {int(land.sum())}, belt land {int(belt.sum())}, hot valid times {int(hot.sum())}, "
          f"12 UTC land frac > 40 C = {obs_hot_frac_12:.4f}", flush=True)

    # ------------------------------------------------------------------ model files
    files = a.files or sorted(glob.glob(os.path.join(EVAL, "*.h5")))
    models = {}
    for p in files:
        if os.path.basename(p) == "obs_tmp.h5":
            continue
        f = h5py.File(p, "r")
        if f.attrs["n_done"] < f.attrs["n_init"]:
            print(f"skip incomplete {p} ({f.attrs['n_done']}/{f.attrs['n_init']})")
            continue
        key = str(f.attrs["model"])
        M = int(f.attrs["members"])
        models[key] = {"f": f, "tag": os.path.basename(p)[:-3], "members": M, "stride": int(f.attrs["stride"]),
                       "inits": [t.decode() for t in f["init_time"][()]], "lead_h": f["lead_h"][()].tolist(),
                       "label": STYLE[key][0] + (f" ({M})" if M > 1 else ""), "color": STYLE[key][1]}
    assert models, "no complete model files"
    lead_h = next(iter(models.values()))["lead_h"]
    assert all(m["lead_h"] == lead_h for m in models.values())
    inits = sorted(set.intersection(*[set(m["inits"]) for m in models.values()]))
    N, nL = len(inits), len(lead_h)
    for m in models.values():
        ipos = {t: i for i, t in enumerate(m["inits"])}
        m["pos"] = None if len(m["inits"]) == N else np.array([ipos[t] for t in inits])
    iidx = np.array([tpos[t] for t in inits])
    vidx = np.array([[tpos[(parse_t(t) + dt.timedelta(hours=L)).strftime("%Y-%m-%dT%H")] for L in lead_h] for t in inits])
    dh = np.array([[doy_hr(times[v]) for v in row] for row in vidx])  # (N, nL, 2)
    print(f"models: {[(k, m['tag'], len(m['inits'])) for k, m in models.items()]}; common inits {N} "
          f"({inits[0]} .. {inits[-1]})", flush=True)
    clim = np.load(CLIM)
    P = {thr: clim[f"p_gt{thr}"] for thr in THR}  # (366, 4, H, W) float16

    def read(m, key, L):
        x = m["f"][key][:, L]
        return x if m["pos"] is None else x[m["pos"]]

    names = list(models) + ["persistence"]
    R = {k: {n: [] for n in names} for k in ("rmse_all", "rmse_land", "bias_land", "belt_hot_rmse", "belt_hot_bias")}
    R["n_hot"] = []
    R["obs_freq_land"] = {thr: [] for thr in THR}
    R["brier"] = {msk: {thr: {n: [] for n in names + ["climatology"]} for thr in THR} for msk in ("land", "all")}
    R["contingency"] = {thr: {n: [] for n in names} for thr in (40, 45)}
    rmse_map = {}
    L72 = lead_h.index(72)
    for L in range(nL):
        o = O[vidx[:, L]].astype(np.float32) / 100.0  # (N, H, W) C
        hsel = hot[vidx[:, L]]
        R["n_hot"].append(int(hsel.sum()))
        oe = {thr: o > thr for thr in THR}
        for thr in THR:
            R["obs_freq_land"][thr].append(float(wmean(oe[thr].astype(np.float32), wn["land"]).mean()))
            pc = P[thr][dh[:, L, 0], dh[:, L, 1]].astype(np.float32)
            bsc = wmean((pc - oe[thr]) ** 2, wn["land"]).mean()
            R["brier"]["land"][thr]["climatology"].append(float(bsc))
            R["brier"]["all"][thr]["climatology"].append(float(wmean((pc - oe[thr]) ** 2, wn["all"]).mean()))
            del pc
        for n in names:
            if n == "persistence":
                x = O[iidx].astype(np.float32) / 100.0
            else:
                x = read(models[n], "tmp", L).astype(np.float32) / 100.0
            e2 = (x - o) ** 2
            R["rmse_all"][n].append(float(np.sqrt(wmean(e2, wn["all"])).mean()))
            R["rmse_land"][n].append(float(np.sqrt(wmean(e2, wn["land"])).mean()))
            R["bias_land"][n].append(float(wmean(x - o, wn["land"]).mean()))
            if hsel.any():
                R["belt_hot_rmse"][n].append(float(np.sqrt(wmean(e2[hsel], wn["belt"])).mean()))
                R["belt_hot_bias"][n].append(float(wmean((x - o)[hsel], wn["belt"]).mean()))
            else:
                R["belt_hot_rmse"][n].append(None)
                R["belt_hot_bias"][n].append(None)
            if L == L72:
                rmse_map[n] = np.sqrt(e2.mean(axis=0))
            del e2
            for thr in THR:
                if n != "persistence" and models[n]["members"] > 1:
                    p = read(models[n], f"n_gt{thr}", L).astype(np.float32) / models[n]["members"]
                else:
                    p = (x > thr).astype(np.float32)
                for msk in ("land", "all"):
                    R["brier"][msk][thr][n].append(float(wmean((p - oe[thr]) ** 2, wn[msk]).mean()))
                if thr in (40, 45):
                    R["contingency"][thr][n].append(contingency(x[:, land] > thr, oe[thr][:, land]))
                del p
            del x
        print(f"lead {lead_h[L]:3d} h: rmse_all " + " ".join(f"{n}={R['rmse_all'][n][-1]:.3f}" for n in names), flush=True)
    R["bss_land"] = {thr: {n: [1 - b / c if c > 0 else None for b, c in zip(R["brier"]["land"][thr][n], R["brier"]["land"][thr]["climatology"])]
                           for n in names} for thr in THR}

    # ------------------------------------------------------------------ sanity checks
    san = {"obs_12utc_land_frac_gt40_2019": obs_hot_frac_12,
           "persistence_bss40_006h": R["bss_land"][40]["persistence"][0],
           "persistence_bss40_120h": R["bss_land"][40]["persistence"][-1],
           "climatology_bss": 0.0}
    if "crps_v2" in models:  # logged test values of this checkpoint: brier_TMP_gt40_006h = 0.00241, obs_freq = 0.01034
        m = models["crps_v2"]
        vi = np.array([tpos[(parse_t(t) + dt.timedelta(hours=lead_h[0])).strftime("%Y-%m-%dT%H")] for t in m["inits"]])
        oe40 = (O[vi] > 4000).astype(np.float32)
        p = m["f"]["n_gt40"][:, 0].astype(np.float32) / m["members"]
        san["unet_ens_brier40_006h_allgrid_allinits"] = float(wmean((p - oe40) ** 2, wn["all"]).mean())
        san["unet_ens_brier40_006h_logged"] = 0.0024097990244627
        san["obs_freq40_006h_allgrid_allinits"] = float(wmean(oe40, wn["all"]).mean())
        san["obs_freq40_006h_logged"] = 0.010336237959563732
        del oe40, p
    print("sanity:", json.dumps(san, indent=1), flush=True)

    # ------------------------------------------------------------------ case study
    case = {"init": CASE_INIT, "leads_h": CASE_LEADS, "valid": [], "panels": {}}
    ci = {k: m["inits"].index(CASE_INIT) for k, m in models.items() if CASE_INIT in m["inits"]}
    for L in CASE_LEADS:
        v = (parse_t(CASE_INIT) + dt.timedelta(hours=L)).strftime("%Y-%m-%dT%H")
        case["valid"].append(v)
    Li = [lead_h.index(L) for L in CASE_LEADS]
    panels = [("obs", "Observed", None)]
    for k in ("gt", "baseline", "crps_v2", "gt_crps"):
        if k in ci:
            panels.append((k, models[k]["label"] + (" mean" if models[k]["members"] > 1 else ""), "tmp"))
            if models[k]["members"] > 1:
                panels.append((k, models[k]["label"] + " p(>45 C)", "n_gt45"))
    ext = [lon[0], lon[-1], lat[0], lat[-1]]
    fig, axs = plt.subplots(len(CASE_LEADS), len(panels), figsize=(2.6 * len(panels), 2.5 * len(CASE_LEADS)), squeeze=False)
    for r, (L, li, v) in enumerate(zip(CASE_LEADS, Li, case["valid"])):
        for c, (k, title, key) in enumerate(panels):
            ax = axs[r, c]
            if k == "obs":
                x, cm, vmin, vmax = O[tpos[v]] / 100.0, "Reds", 20, 48
            elif key == "tmp":
                x, cm, vmin, vmax = models[k]["f"]["tmp"][ci[k], li] / 100.0, "Reds", 20, 48
            else:
                x, cm, vmin, vmax = models[k]["f"][key][ci[k], li] / models[k]["members"], "Blues", 0, 1
            x = np.where(land, x, np.nan)
            im = ax.imshow(x, origin="lower", extent=ext, cmap=cm, vmin=vmin, vmax=vmax, interpolation="nearest")
            ax.add_patch(Rectangle((a.belt[2], a.belt[0]), a.belt[3] - a.belt[2], a.belt[1] - a.belt[0], fill=False, lw=0.8, ec="#555"))
            ax.set_xticks([]), ax.set_yticks([])
            if r == 0:
                ax.set_title(title, fontsize=9)
            if c == 0:
                ax.set_ylabel(f"+{L} h\nvalid {v}", fontsize=8)
            if r == len(CASE_LEADS) - 1:
                fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.05, pad=0.03,
                             label="TMP (C)" if cm == "Reds" else "p(TMP > 45 C)")
            case["panels"].setdefault(title, []).append(float(np.nanmean(np.where(belt, x, np.nan))))
    fig.suptitle(f"May 2019 heat wave: init {CASE_INIT} UTC (land only, box = NW heat belt)", fontsize=10)
    fig.savefig(os.path.join(figdir, "case_study_may2019.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)

    # belt-mean time series May 20 - Jun 5, obs vs 24 h and 72 h forecasts
    t0, t1 = parse_t(SERIES[0]), parse_t(SERIES[1])
    vt = [t for t in times if t0 <= parse_t(t) <= t1]
    wb = wn["belt"]
    series = {"valid": vt, "obs": [float((O[tpos[t]] / 100.0 * wb).sum()) for t in vt], "hot": [bool(hot[tpos[t]]) for t in vt]}
    fig, axs = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    xs = [parse_t(t) for t in vt]
    for ax, L in zip(axs, (24, 72)):
        li = lead_h.index(L)
        ax.plot(xs, series["obs"], color="black", lw=2, label="Observed")
        for k, m in models.items():
            ipos = {t: i for i, t in enumerate(m["inits"])}
            ys = []
            for t in vt:
                ti = (parse_t(t) - dt.timedelta(hours=L)).strftime("%Y-%m-%dT%H")
                ys.append(float((m["f"]["tmp"][ipos[ti], li] / 100.0 * wb).sum()) if ti in ipos else np.nan)
            series[f"{k}_{L}h"] = ys
            ok = ~np.isnan(ys)
            ax.plot(np.array(xs)[ok], np.array(ys)[ok], color=m["color"], lw=1.5, marker=".", ms=4, label=m["label"])
        ax.axhline(40, color="#c3c2b7", lw=0.8, ls="--")
        ax.set_ylabel("belt land-mean TMP (C)")
        ax.set_title(f"{L} h lead", fontsize=9, loc="left")
        ax.grid(color="#e1e0d9", lw=0.5)
    axs[0].legend(fontsize=8, frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.suptitle(f"NW heat belt {a.belt[0]:g}-{a.belt[1]:g} N, {a.belt[2]:g}-{a.belt[3]:g} E, May 20 - Jun 5 2019", fontsize=10)
    fig.autofmt_xdate()
    fig.savefig(os.path.join(figdir, "belt_timeseries_may2019.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------ figures vs lead
    def line(ax, n, ys, **kw):
        lab, col = (models[n]["label"], models[n]["color"]) if n in models else STYLE[n]
        ax.plot(lead_h, ys, color=col, lw=2, label=lab, **kw)

    fig, ax = plt.subplots(figsize=(9, 5))
    for n in names:
        line(ax, n, R["rmse_all"][n])
    ymax = 1.15 * max(max(R["rmse_all"][n]) for n in models)
    ax.set_ylim(0, max(ymax, 2.5))
    logged = json.load(open(LOGGED))
    for k, m in models.items():
        if m["tag"] in logged:
            ys = [logged[m["tag"]].get(f"w_rmse_TMP_{L:03d}h") for L in lead_h]
            ax.plot(lead_h, ys, color=m["color"], lw=1, ls=":", label=f"{m['label']} logged test")
    for (lab, ys), mk in zip(PAPER_RMSE.items(), "osd"):
        ax.plot(LEADS_TAB, ys, color="#777", lw=1, ls="--", marker=mk, ms=5, label=lab)
    ax.set_xlabel("lead time (h)"), ax.set_ylabel("TMP RMSE (K), lat-weighted, full grid")
    ax.set_xticks(lead_h[1::2]), ax.grid(color="#e1e0d9", lw=0.5)
    ax.legend(fontsize=8, frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
    ax.set_title("Test 2019 2 m temperature RMSE vs lead (persistence clipped where off-scale)", fontsize=10, loc="left")
    fig.savefig(os.path.join(figdir, "rmse_vs_lead.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, thr in zip(axs, THR):
        for n in names:
            line(ax, n, R["bss_land"][thr][n])
        ax.axhline(0, color="#c3c2b7", lw=0.8)
        ax.set_title(f"TMP > {thr} C", fontsize=9, loc="left"), ax.set_xlabel("lead time (h)"), ax.grid(color="#e1e0d9", lw=0.5)
        ax.set_ylim(-1, 1)  # persistence goes far below (diurnal cycle); values are in heat2019.json
    axs[0].set_ylabel("Brier skill score vs day-of-year climatology (land)")
    axs[0].legend(fontsize=8, frameon=False)
    fig.savefig(os.path.join(figdir, "bss_vs_lead.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)

    fig, axs = plt.subplots(2, 4, figsize=(15, 6.5), sharex=True)
    for r, thr in enumerate((40, 45)):
        for c, (sc, lab) in enumerate((("pod", "POD"), ("far", "FAR"), ("ets", "ETS"), ("fbi", "frequency bias"))):
            ax = axs[r, c]
            for n in names:
                line(ax, n, [d[sc] for d in R["contingency"][thr][n]])
            if sc == "fbi":
                ax.axhline(1, color="#c3c2b7", lw=0.8)
            ax.set_title(f"{lab}, TMP > {thr} C (land)", fontsize=9, loc="left"), ax.grid(color="#e1e0d9", lw=0.5)
            if r == 1:
                ax.set_xlabel("lead time (h)")
    axs[0, 0].legend(fontsize=8, frameon=False)
    fig.savefig(os.path.join(figdir, "contingency_vs_lead.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for n in names:
        line(axs[0], n, R["belt_hot_rmse"][n])
        line(axs[1], n, R["belt_hot_bias"][n])
    axs[1].axhline(0, color="#c3c2b7", lw=0.8)
    axs[0].set_ylabel("TMP RMSE (K)"), axs[1].set_ylabel("TMP bias (K), forecast - obs")
    for ax in axs:
        ax.set_xlabel("lead time (h)"), ax.grid(color="#e1e0d9", lw=0.5)
    axs[0].legend(fontsize=8, frameon=False)
    fig.suptitle(f"NW heat belt, hot valid times (>= {a.hot_frac:.0%} of belt land > 40 C; "
                 f"{min(R['n_hot'])}-{max(R['n_hot'])} of {N} inits per lead)", fontsize=10)
    fig.savefig(os.path.join(figdir, "belt_hotday_rmse_bias.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)

    fig, axs = plt.subplots(1, len(names), figsize=(3.4 * len(names), 3.8), squeeze=False)
    vmax = float(np.nanpercentile(np.stack([np.where(land, rmse_map[n], np.nan) for n in names]), 99))
    for ax, n in zip(axs[0], names):
        im = ax.imshow(np.where(land, rmse_map[n], np.nan), origin="lower", extent=ext, cmap="Reds", vmin=0, vmax=vmax)
        ax.add_patch(Rectangle((a.belt[2], a.belt[0]), a.belt[3] - a.belt[2], a.belt[1] - a.belt[0], fill=False, lw=0.8, ec="#555"))
        ax.set_title(models[n]["label"] if n in models else STYLE[n][0], fontsize=9)
        ax.set_xticks([]), ax.set_yticks([])
    fig.colorbar(im, ax=axs[0].tolist(), fraction=0.02, pad=0.02, label="TMP RMSE at 72 h (K)")
    fig.savefig(os.path.join(figdir, "rmse_map_72h.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------ json + md
    out = {
        "n_common_inits": N, "inits": [inits[0], inits[-1]], "lead_h": lead_h, "belt": a.belt, "hot_frac": a.hot_frac,
        "n_land": int(land.sum()), "n_belt_land": int(belt.sum()),
        "models": {k: {kk: v for kk, v in m.items() if kk in ("tag", "members", "stride", "label")} | {"n_inits": len(m["inits"])}
                   for k, m in models.items()},
        "paper_reference": {"rmse_TMP_K_at_" + "_".join(map(str, LEADS_TAB)): PAPER_RMSE, "crps_TMP_diffusion_unet": PAPER_CRPS},
        "metrics": R, "sanity": san, "case_study": case, "belt_series": series,
    }
    json.dump(out, open(os.path.join(RES, "heat2019.json"), "w"), indent=1, default=lambda x: None if x is None else float(x))

    li_tab = [lead_h.index(L) for L in LEADS_TAB]
    labels = {n: (models[n]["label"] if n in models else STYLE[n][0]) for n in names}
    row = lambda name, vals, f="{:.3f}": f"| {name} | " + " | ".join("-" if v is None else f.format(v) for v in vals) + " |"
    hdr = f"| model | {' | '.join(f'{L} h' for L in LEADS_TAB)} |\n|---|{'---|' * len(LEADS_TAB)}"
    md = [f"# Heat-wave evaluation, test 2019\n",
          f"Common init times: {N} ({inits[0]} .. {inits[-1]} UTC), 20 leads (6..120 h). Land cells {int(land.sum())}, "
          f"NW heat belt {a.belt[0]:g}-{a.belt[1]:g} N {a.belt[2]:g}-{a.belt[3]:g} E ({int(belt.sum())} land cells); hot valid time = "
          f">= {a.hot_frac:.0%} of belt land cells above 40 C ({int(hot.sum())} of {len(times)} 2019 times). "
          "Lat-weighted scores; RMSE = mean over inits of the per-field weighted RMSE (the logged metric). "
          "Ensembles: tmp = member mean, probabilities = member fraction. Persistence = obs at init time.\n",
          "Models: " + "; ".join(f"{m['label']} = {m['tag']} ({len(m['inits'])} inits, stride {m['stride']})" for m in models.values()) + "\n",
          "## TMP RMSE (K), full grid (comparable with the paper's Fig. 1 and the logged test runs)\n", hdr]
    for n in names:
        md.append(row(labels[n], [R["rmse_all"][n][i] for i in li_tab]))
    for k, m in models.items():
        if m["tag"] in logged:
            md.append(row(f"{m['label']} logged test (all 1439 inits)", [logged[m["tag"]].get(f"w_rmse_TMP_{L:03d}h") for L in LEADS_TAB]))
    for lab, ys in PAPER_RMSE.items():
        md.append(row(lab, ys, "{:.2f}"))
    md += ["\n## TMP RMSE and bias (K), land only\n", hdr]
    for n in names:
        md.append(row(labels[n] + " RMSE", [R["rmse_land"][n][i] for i in li_tab]))
    for n in names:
        md.append(row(labels[n] + " bias", [R["bias_land"][n][i] for i in li_tab], "{:+.3f}"))
    md += [f"\n## NW heat belt on hot valid times (K); hot inits per lead: {[R['n_hot'][i] for i in li_tab]}\n", hdr]
    for n in names:
        md.append(row(labels[n] + " RMSE", [R["belt_hot_rmse"][n][i] for i in li_tab]))
    for n in names:
        md.append(row(labels[n] + " bias", [R["belt_hot_bias"][n][i] for i in li_tab], "{:+.3f}"))
    for thr in THR:
        freqs = ", ".join(f"{R['obs_freq_land'][thr][i]:.4f}" for i in li_tab)
        md += [f"\n## Brier score x 1000 (land) and Brier skill score vs climatology, TMP > {thr} C\n",
               f"Observed land frequency: {freqs} at {LEADS_TAB} h valid times.\n", hdr]
        md.append(row("climatology BS x1000", [1000 * R["brier"]["land"][thr]["climatology"][i] for i in li_tab]))
        for n in names:
            md.append(row(labels[n] + " BS x1000", [1000 * R["brier"]["land"][thr][n][i] for i in li_tab]))
        for n in names:
            md.append(row(labels[n] + " BSS", [R["bss_land"][thr][n][i] for i in li_tab], "{:+.3f}"))
    for thr in (40, 45):
        md += [f"\n## Contingency scores, TMP > {thr} C, land cells (POD / FAR / ETS / frequency bias)\n", hdr]
        for n in names:
            md.append(row(labels[n], [" / ".join(f"{R['contingency'][thr][n][i][s]:.2f}" for s in ("pod", "far", "ets", "fbi")) for i in li_tab], "{}"))
    md += ["\n## CRPS reference (not recomputed here; logged test values of the ensemble checkpoints vs the paper's diffusion UNet)\n", hdr]
    for k, m in models.items():
        if m["tag"] in logged and f"crps_TMP_006h" in logged[m["tag"]]:
            md.append(row(f"{m['label']} logged CRPS TMP (K)", [logged[m["tag"]].get(f"crps_TMP_{L:03d}h") for L in LEADS_TAB]))
    md.append(row("diffusion UNet (paper) CRPS TMP (K)", PAPER_CRPS, "{:.2f}"))
    md += ["\n## Case study: init 2019-05-24 12 UTC, belt land-mean TMP (C) per panel at +24/48/72/96/120 h\n",
           f"| panel | {' | '.join(case['valid'])} |\n|---|{'---|' * len(CASE_LEADS)}"]
    for title, vals in case["panels"].items():
        md.append(row(title, vals, "{:.2f}"))
    md += ["\n## Sanity checks\n"] + [f"- {k}: {v:.5f}" for k, v in san.items()] + [
        "\nFigures: replication/results/figures/{rmse_vs_lead,bss_vs_lead,contingency_vs_lead,belt_hotday_rmse_bias,"
        "rmse_map_72h,case_study_may2019,belt_timeseries_may2019}.png"]
    open(os.path.join(RES, "heat2019.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
