"""120 h TMP rollouts of the replication models over test 2019, stored compactly for analyze_heat.py.

Model mode (GPU, run from IndiaWeatherBench/ so india_benchmark imports; see eval_heat.sbatch):
    python eval_heat.py --model gt --ckpt RUNS/gt_baseline_bs32_full/checkpoints/epoch_088.ckpt \
        --batch-size 8 -- --config configs/boundary_forcing_gt.yaml --data.root_dir=... [LightningCLI args]
Everything after "--" goes to LightningCLI exactly as in test_boundary_forcing.py (IWB_MODULE=crps
selects the ensemble module). Output eval/<run dir>_<ckpt stem>.h5: init_time (S13, YYYY-MM-DDTHH),
lead_h (20,), tmp int16 (N, 20, 256, 256) in centi-degrees C (ensemble mean for ensembles); ensembles
also tmp_std int16 (centi-K, ddof=1) and n_gt40/n_gt42/n_gt45 uint8 member counts. --stride/--offset
select init times by their index in the test split (0 = 2019-01-01 00 UTC, so --stride 2 --offset 0
keeps the 00/12 UTC inits). The file is written per batch and resumes from attrs["n_done"].

Obs mode (CPU): python eval_heat.py --obs  ->  eval/obs_tmp.h5 with tmp int16 (N_times, 256, 256),
time (S13), LAND, lat, lon for every 2019 test file. Init -> valid alignment is by time string.
"""
import argparse
import glob
import json
import os
import sys
import time

import h5py
import numpy as np
import torch

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

OUT_DIR = "/burg/glab/users/mck2199/IndiaWeatherBench/eval"
DATA = "/burg/glab/users/mck2199/IndiaWeatherBench/indibench_h5_full"
THR_C = [40.0, 42.0, 45.0]
H = W = 256


def time_str(path):
    """2019-05-24_02.h5 -> 2019-05-24T12 (slot index times 6 h)."""
    b = os.path.basename(path)
    return f"{b[:10]}T{6 * int(b[11:13]):02d}"


def centi_c(t_K):
    return np.clip(np.round((np.asarray(t_K, np.float32) - 273.15) * 100.0), -32768, 32767).astype(np.int16)


def write_obs(out_dir):
    files = sorted(glob.glob(f"{DATA}/test/*.h5"))
    n = len(files)
    norm = json.load(open(f"{DATA}/norm_params.json"))
    out = os.path.join(out_dir, "obs_tmp.h5")
    t0 = time.time()
    with h5py.File(out, "w") as f:
        tmp = f.create_dataset("tmp", (n, H, W), np.int16, chunks=(8, H, W))
        for i, p in enumerate(files):
            with h5py.File(p, "r", locking=False) as g:
                tmp[i] = centi_c(g["TMP"][()])
                if i == 0:
                    f.create_dataset("LAND", data=(g["LAND"][()] > 0.5).astype(np.uint8))
            if i % 200 == 0:
                print(f"{i}/{n} {time.time() - t0:.0f}s", flush=True)
        f.create_dataset("time", data=np.array([time_str(p) for p in files], dtype="S13"))
        f.create_dataset("lat", data=np.array(norm["lat"], np.float64))
        f.create_dataset("lon", data=np.array(norm["lon"], np.float64))
        f.attrs.update(data_dir=DATA, n_times=n, units="tmp: centi-degrees C (round((K - 273.15) * 100))")
        land = f["LAND"][()].astype(bool)
        hot12 = (tmp[2::4][:, land] > 4000).mean()  # 12 UTC land fraction > 40 C
    print(f"wrote {out}: {n} times, land cells {int(land.sum())}, 12 UTC land frac > 40 C = {hot12:.4f}")


def run_model(a, cli_args):
    from lightning.pytorch.cli import LightningCLI
    from torch.utils.data import DataLoader, Subset
    from india_benchmark.datasets.datamodule import IndiaDataModule, collate_fn_with_filenames
    from india_benchmark.models.boundary_forcing_module import BoundaryForcingModule
    from india_benchmark.models.boundary_forcing_crps_module import BoundaryForcingCRPSModule

    is_ens = a.model in ("crps_v2", "gt_crps")
    module_cls = BoundaryForcingCRPSModule if os.environ.get("IWB_MODULE", "") == "crps" else BoundaryForcingModule
    assert is_ens == (module_cls is BoundaryForcingCRPSModule), "ensemble models need IWB_MODULE=crps (and only they)"
    assert not is_ens or a.members >= 2, "--members >= 2 for ensemble models"
    sys.argv = sys.argv[:1]  # LightningCLI warns when sys.argv and args are both set
    cli = LightningCLI(
        model_class=module_cls, datamodule_class=IndiaDataModule, run=False, seed_everything_default=42,
        save_config_callback=None, parser_kwargs={"parser_mode": "omegaconf"},
        args=cli_args + ["--trainer.logger=false"],
    )
    model, dm, trainer = cli.model, cli.datamodule, cli.trainer
    model.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=False)["state_dict"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(dev).eval()
    model.trainer = trainer  # predict_step reads self.trainer.datamodule for the normalisation
    trainer.datamodule = dm
    dm.hparams.return_filename = True
    dm.setup("test")
    ds = dm.data_test
    n_in, n_out = dm.hparams.n_input_steps, dm.hparams.n_test_outoput_steps
    ti = list(dm.hparams.variables).index("TMP")
    mean, std = float(dm.transform_mean[ti]), float(dm.transform_std[ti])
    thr_K = torch.tensor(THR_C, device=dev) + 273.15

    # dataset item i uses files i .. i+n_in+n_out-1; the init time is file i+n_in-1
    idxs = [i for i in range(len(ds)) if (i + n_in - 1) % a.stride == a.offset][: a.limit or None]
    init_times = np.array([time_str(ds.h5_files[i + n_in - 1]) for i in idxs], dtype="S13")
    n = len(idxs)
    tag = f"{os.path.basename(os.path.dirname(os.path.dirname(a.ckpt)))}_{os.path.splitext(os.path.basename(a.ckpt))[0]}"
    out = os.path.join(a.out_dir, tag + ".h5")
    print(f"{tag}: {n} inits ({init_times[0].decode()} .. {init_times[-1].decode()}), {n_out} leads, "
          f"members={a.members if is_ens else 1}, batch={a.batch_size}, device={dev} -> {out}", flush=True)

    os.makedirs(a.out_dir, exist_ok=True)
    f = h5py.File(out, "a", rdcc_nbytes=512 * 2**20, rdcc_nslots=100003)
    if "tmp" in f:
        assert f.attrs["n_init"] == n and f.attrs["members"] == (a.members if is_ens else 1) and \
            f.attrs["stride"] == a.stride and f.attrs["offset"] == a.offset, f"{out} exists with other settings"
        n_done = int(f.attrs["n_done"])
        print(f"resuming at {n_done}/{n}", flush=True)
    else:
        n_done = 0
        f.create_dataset("init_time", data=init_times)
        f.create_dataset("lead_h", data=np.arange(1, n_out + 1) * dm.hparams.lead_time)
        ch = (min(8, n), 1, H, W)  # analyze_heat.py reads one lead for all inits at a time
        f.create_dataset("tmp", (n, n_out, H, W), np.int16, chunks=ch)
        if is_ens:
            f.create_dataset("tmp_std", (n, n_out, H, W), np.int16, chunks=ch)
            for thr in THR_C:
                f.create_dataset(f"n_gt{thr:g}", (n, n_out, H, W), np.uint8, chunks=ch)
        f.attrs.update(
            model=a.model, ckpt=a.ckpt, members=a.members if is_ens else 1, stride=a.stride, offset=a.offset,
            n_init=n, n_done=0, seed=a.seed,
            units="tmp: centi-degrees C of the (ensemble mean) forecast; tmp_std: centi-K ensemble std (ddof=1); "
                  "n_gtXX: members above XX C",
        )

    dl = DataLoader(Subset(ds, idxs[n_done:]), batch_size=a.batch_size, shuffle=False, num_workers=a.num_workers,
                    collate_fn=collate_fn_with_filenames)
    torch.manual_seed(a.seed + n_done)
    pos, t0 = n_done, time.time()
    for bi, (x, y, fn) in enumerate(dl):
        B = x.shape[0]
        got = [time_str(fs[n_in - 1]) for fs in fn]
        assert got == [s.decode() for s in init_times[pos:pos + B]], f"init time mismatch at {pos}: {got}"
        x, y = x.to(dev), y.to(dev)
        with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            if is_ens:
                t_mean = torch.empty(B, n_out, H, W, device=dev)
                t_std = torch.empty_like(t_mean)
                cnt = torch.empty(len(THR_C), B, n_out, H, W, dtype=torch.uint8, device=dev)
                for step, pred in model.unroll_members(x, y, a.members):
                    t = pred[:, :, ti].float() * std + mean  # (B, M, H, W) Kelvin
                    t_mean[:, step] = t.mean(dim=1)
                    t_std[:, step] = t.std(dim=1)
                    for k in range(len(THR_C)):
                        cnt[k, :, step] = (t > thr_K[k]).sum(dim=1).to(torch.uint8)
            else:
                t_mean = model.unroll_prediction(x, y)[:, :, ti].float() * std + mean
        f["tmp"][pos:pos + B] = centi_c(t_mean.cpu().numpy())
        if is_ens:
            f["tmp_std"][pos:pos + B] = np.clip(np.round(t_std.cpu().numpy() * 100.0), 0, 32767).astype(np.int16)
            for k, thr in enumerate(THR_C):
                f[f"n_gt{thr:g}"][pos:pos + B] = cnt[k].cpu().numpy()
        pos += B
        f.attrs["n_done"] = pos
        f.flush()
        if bi % 10 == 0:
            el = time.time() - t0
            print(f"{pos}/{n} {el:.0f}s eta {el / (pos - n_done) * (n - pos):.0f}s", flush=True)
    land_frac = float((f["tmp"][:, 0] > 4000).mean())
    f.close()
    print(f"done {pos}/{n} in {time.time() - t0:.0f}s; frac(> 40 C) at 6 h over the grid = {land_frac:.4f}")


def main():
    argv = sys.argv[1:]
    sep = argv.index("--") if "--" in argv else len(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["baseline", "gt", "era5land", "gt_era5land", "crps_v2", "gt_crps"])
    ap.add_argument("--ckpt")
    ap.add_argument("--members", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: only the first n inits")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--obs", action="store_true", help="write obs_tmp.h5 instead of running a model")
    a = ap.parse_args(argv[:sep])
    if a.obs:
        os.makedirs(a.out_dir, exist_ok=True)
        return write_obs(a.out_dir)
    assert a.model and a.ckpt, "--model and --ckpt are required"
    run_model(a, argv[sep + 1:])


if __name__ == "__main__":
    sys.exit(main())
