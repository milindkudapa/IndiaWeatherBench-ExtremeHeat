#!/bin/bash
# CPU-only integration checks: unit tests, LightningCLI dry parse of every config, bash -n on the sbatch scripts.
# Usage: bash replication/tests/run_all.sh   (~15 min on the login node; each lightning import takes ~2 min)
set -u
PROJ=/burg-archive/home/mck2199/ML-Project
GRAPH=/burg/glab/users/mck2199/IndiaWeatherBench/graphs/multiscale
DATA=/burg/glab/users/mck2199/IndiaWeatherBench/indibench_h5_full
source $PROJ/venv/bin/activate
cd $PROJ
rc=0
run() { echo "=== $*"; "$@" && echo "=== PASS: $*" || { echo "=== FAIL($?): $*"; rc=1; }; }
dry() {  # dry parse (run=False) of one config on CPU: param counts, hparams, checkpoint monitor, threshold npz
python - "$@" <<'PY'
import os, sys
from lightning.pytorch.cli import LightningCLI
from lightning.pytorch.callbacks import ModelCheckpoint
from india_benchmark.datasets.datamodule import IndiaDataModule
from india_benchmark.models.boundary_forcing_module import BoundaryForcingModule
from india_benchmark.models.boundary_forcing_crps_module import BoundaryForcingCRPSModule

cfg = sys.argv[1]
MODULE = BoundaryForcingCRPSModule if os.environ.get("IWB_MODULE", "") == "crps" else BoundaryForcingModule
args = ["--config", cfg, "--trainer.accelerator=cpu", "--trainer.devices=1", "--trainer.strategy=auto",
        "--trainer.logger=false", "--data.num_workers=0"] + sys.argv[2:]
cli = LightningCLI(model_class=MODULE, datamodule_class=IndiaDataModule, seed_everything_default=42,
                   save_config_callback=None, run=False, args=args,
                   parser_kwargs={"parser_mode": "omegaconf", "error_handler": None})
m = cli.model
print(f"CONFIG={os.path.basename(cfg)} MODULE={type(m).__name__} NET={type(m.net).__name__}")
print(f"PARAMS total={sum(p.numel() for p in m.parameters())/1e6:.2f}M net={sum(p.numel() for p in m.net.parameters())/1e6:.2f}M")
hp = dict(m.hparams); hp.pop("net", None)
for k in sorted(hp):
    v = hp[k]
    if k == "variables": v = f"{len(v)} vars"
    print(f"  model.{k} = {v}")
dm = cli.datamodule.hparams
print(f"  data: batch_size={dm.get('batch_size')} n_input_steps={dm.get('n_input_steps')} n_output_steps={dm.get('n_output_steps')} root_dir={dm.get('root_dir')}")
print(f"  trainer: max_epochs={cli.trainer.max_epochs} accumulate={cli.trainer.accumulate_grad_batches} precision={cli.trainer.precision}")
for cb in cli.trainer.callbacks:
    if isinstance(cb, ModelCheckpoint):
        print(f"  checkpoint monitor={cb.monitor} mode={cb.mode} save_top_k={cb.save_top_k} filename={cb.filename}")
if isinstance(m, BoundaryForcingCRPSModule):
    print(f"  net.latent_dim={getattr(m.net, 'latent_dim', None)} conditioning_param_keys={getattr(m.net, 'conditioning_param_keys', None)}")
    path = m.hparams.tw_threshold_path
    m.setup("fit")
    loaded = m._load_thresholds()
    print(f"  tw_threshold_path={path!r} exists={bool(path) and os.path.exists(path)} loaded={loaded}"
          + (f" q95_norm.shape={tuple(m.tw_q95_norm.shape)} q95_K[min,max]=({m.tw_q95_K.min():.2f},{m.tw_q95_K.max():.2f})" if loaded else ""))
print("DRY_PARSE_OK")
PY
}
run python replication/tests/test_crps.py
run python replication/tests/test_graph_transformer.py
run dry configs/boundary_forcing_unet.yaml --data.root_dir=$DATA
run dry configs/boundary_forcing_gt.yaml --data.root_dir=$DATA --model.net.init_args.graph_dir_path=$GRAPH
IWB_MODULE=crps run dry configs/boundary_forcing_unet_crps.yaml --data.root_dir=$DATA
IWB_MODULE=crps run dry configs/boundary_forcing_unet_crps_v2.yaml --data.root_dir=$DATA
IWB_MODULE=crps run dry configs/boundary_forcing_gt_crps.yaml --data.root_dir=$DATA --model.net.init_args.graph_dir_path=$GRAPH --model.init_from_ckpt=
for f in replication/scripts/train_replication.sbatch replication/scripts/test_replication.sbatch replication/scripts/submit_chain.sh; do run bash -n $f; done
exit $rc

# 2026-10-29: rollout checkpointing, init_from_ckpt, member chunking, sidecar, flux rule
python "$PROJ/replication/tests/test_rollout_sidecar.py" || exit 1
# land configs resolve their data roots (needs the sidecar tree with norm_params.json)
SIDE=/burg/glab/users/mck2199/IndiaWeatherBench/indibench_h5_full_land
if [ -f $SIDE/norm_params.json ]; then
  for cfg in boundary_forcing_unet_era5land boundary_forcing_gt_era5land; do
    IWB_MODULE= python - "$cfg" <<'PY' || exit 1
import sys
from lightning.pytorch.cli import LightningCLI
from india_benchmark.datasets.datamodule import IndiaDataModule
from india_benchmark.models.boundary_forcing_module import BoundaryForcingModule
cfg = sys.argv[1]
sys.argv = ['x', '--config', f'/burg-archive/home/mck2199/ML-Project/configs/{cfg}.yaml', '--trainer.accelerator=cpu',
            '--trainer.devices=1', '--trainer.strategy=auto', '--trainer.logger=false', '--data.num_workers=0',
            '--model.net.init_args.graph_dir_path=/burg/glab/users/mck2199/IndiaWeatherBench/graphs/multiscale'] if 'gt' in cfg else \
           ['x', '--config', f'/burg-archive/home/mck2199/ML-Project/configs/{cfg}.yaml', '--trainer.accelerator=cpu',
            '--trainer.devices=1', '--trainer.strategy=auto', '--trainer.logger=false', '--data.num_workers=0']
cli = LightningCLI(BoundaryForcingModule, IndiaDataModule, run=False, parser_kwargs={"parser_mode": "omegaconf"})
dm = cli.datamodule
print(cfg, 'root_dir', dm.hparams.root_dir, 'sidecar_root', dm.hparams.sidecar_root, 'nvars', len(dm.hparams.variables),
      'land mean swvl1', float(dm.transform_mean[dm.hparams.variables.index('swvl1')]))
PY
  done
else
  echo "sidecar tree not built yet; skipping the land config dry parse"
fi
