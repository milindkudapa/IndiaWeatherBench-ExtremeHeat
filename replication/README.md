# IndiaWeatherBench: replication and improvement

All new work lives in this folder. Rewritten 2026-10-18: everything trained on the incomplete training split
was removed from this file and from `results/`.

## Data

- `/burg/glab/users/mck2199/IndiaWeatherBench/indibench_h5_full` (via `ML-Project/data/indibench_h5_full`) is the
  only training root. Built 2026-10-15 by `scripts/repair_train_split.sbatch` (job 10473356): all 26,300 train
  files (the earlier extraction had lost 6,269 of them), 1,460 val (2018) and 1,460 test (2019) files, and the
  archive's original `norm_params.json` (md5 87e51f4f). Every split is strictly 6-hourly.
- Why it matters: `IndiaDataset` builds windows from index-adjacent files, so the missing files had turned 42 % of
  training targets into 12-48 h leads labelled as 6 h. That was the whole replication gap
  (`results/pipeline_gap_audit.md`). `IndiaDataset.check_time_gaps` now refuses a split with gaps
  (`IWB_ALLOW_TIME_GAPS=1` overrides it).
- `indibench_h5_ori` and the ERA5-Land copy `indibench_h5` are still gapped. Do not train on them; the ERA5-Land
  copy needs the same repair before any land-coupling experiment.
- Heat-tail thresholds for the threshold-weighted CRPS: `/burg/glab/users/mck2199/IndiaWeatherBench/stats/
  tmp_quantiles_train.{npz,json}` (per-pixel TMP q90/q95/q99 over the repaired train split, every 2nd file,
  `scripts/compute_tmp_quantiles.sbatch`).

## Environment

- venv `ML-Project/venv` (torch 2.9.1+cu128, lightning 2.5.6, torch_geometric 2.8.0); pins in
  `/burg/glab/users/mck2199/home_offload/ML-Project/requirements.pinned.txt`.
- Run outputs: `/burg/glab/users/mck2199/IndiaWeatherBench/runs/<run_name>/checkpoints/{epoch_XXX,last}.ckpt`.
- SLURM logs: `replication/logs/`; every submitted job is listed in `logs/.submitted_jobs`.

## Models

- UNet (upstream, 36.1M params), deterministic, trained with the paper settings.
- `GraphTransformerLAM` (`IndiaWeatherBench/india_benchmark/models/neural_lam/models/graph_transformer.py`, config
  `configs/boundary_forcing_gt.yaml`): the GraphCast grid-to-mesh encoder and mesh-to-grid decoder with an
  AIFS-style transformer processor (16 pre-LN blocks, hidden 512, 8 heads) over the 6,561 mesh nodes. 59.4M params.
  With `latent_dim: 32` each block gets zero-initialised adaLN conditioning on a latent noise vector (84.9M).
- CRPS ensemble module (`india_benchmark/models/boundary_forcing_crps_module.py`, `IWB_MODULE=crps`): each member is
  the same network conditioned on its own latent noise vector; loss is the almost-fair CRPS (alpha 0.95) plus
  optional threshold-weighted CRPS on TMP above the per-pixel q95 (`tw_weight`), multi-scale CRPS on 2/4/8x pooled
  fields (`ms_scales`, `ms_weight`), and member activation checkpointing for the graph model. Logs `crps_<var>`,
  `ssr_<var>`, `twcrps_TMP`, `brier_TMP_gt40|gt45` and `obs_freq_TMP_gt40|gt45` per lead, plus `w_rmse_<var>` of the
  ensemble mean. Loads a deterministic checkpoint through `init_from_ckpt` (the members start as exact copies).
- Learning-rate schedule sized from optimizer steps (`trainer.estimated_stepping_batches`), printed at start
  as `LR schedule: ...`.
- CPU tests: `tests/run_all.sh` (CRPS math, zero-init equivalence, checkpointing gradients, graph transformer).

## Scripts

- `scripts/train_replication.sbatch`, env `MODEL=baseline|gt|crps|crps_v2|gt_crps` (+ `gc`, `era5land`), `BS`,
  `ACCUM` (effective batch must be 32 = GPUs x BS x ACCUM), `LR`, `TAG` (run-name suffix), `OVERRIDES` (extra CLI args),
  `DATASET` (data root under `ML-Project/data`), `TEST=1` (150-batch smoke test). Default data root is
  `indibench_h5_full`. Two nodes: add `--nodes=2 --constraint="[a100|a40]"`.
- `scripts/submit_chain.sh MODEL N [sbatch args]` chains N 12 h jobs; runs resume from `last.ckpt`.
- `scripts/test_replication.sbatch` (MODEL, CKPT): 2019 test, 20-step (120 h) rollouts.
- `scripts/collect_test_results.py <test logs>` appends to `results/test2019_replication.{json,md}` next to the
  paper's numbers (`results/paper_reference_numbers.md`).

## Results, test 2019 (repaired data)

| model | params | TMP (K) 6/24/72/120 h | PRMSL (Pa) | HGT500 (m) | UGRD (m/s) |
|---|---|---|---|---|---|
| paper UNet | 25-30M | 1.12 / 1.43 / 1.72 / 1.95 | 63 / 90 / 115 / 135 | 4.6 / 7.6 / 11.7 / 14.3 | 0.83 / 1.12 / 1.32 / 1.50 |
| paper Graphcast | 25-30M | 0.95 / 1.18 / 1.47 / 1.70 | 57 / 80 / 108 / 125 | 4.3 / 6.7 / 10.7 / 12.0 | 0.80 / 1.08 / 1.27 / 1.40 |
| paper Stormer | 25-30M | 1.03 / 1.28 / 1.57 / 1.78 | 58 / 76 / 104 / 124 | 4.1 / 6.1 / 9.0 / 10.2 | 0.81 / 1.06 / 1.25 / 1.37 |
| our UNet `unet_baseline_bs32_full/epoch_099` | 36.1M | 1.13 / 1.44 / 2.00 / 2.36 | 64 / 97 / 137 / 160 | 4.4 / 8.4 / 14.5 / 17.4 | 0.84 / 1.19 / 1.53 / 1.71 |
| our graph transformer `gt_baseline_bs32_full/epoch_088` | 59.4M | 0.94 / 1.23 / 1.58 / 1.71 | 57 / 85 / 113 / 124 | 4.2 / 7.0 / 11.2 / 13.6 | 0.83 / 1.12 / 1.37 / 1.47 |

Paper values are read off its figures. The UNet replicates the paper at 6-24 h and is 15-20 % worse at 72-120 h.
The graph transformer matches the paper's best model (Graphcast) on TMP at 6 and 120 h and on PRMSL at 6 and
120 h, is 4-8 % worse at 24-72 h, and trails Stormer on HGT500 and UGRD at long leads, with twice the parameters.

## Running (launched 2026-10-18)

- Heat-tail thresholds on the repaired data: job 10610348.
- `gt_crps_bs32_full`: CRPS ensemble of the graph transformer from `gt_baseline_bs32_full/epoch_088`, 20 epochs,
  2 nodes, BS=1 ACCUM=8, 4 members, 4 evaluation members; jobs 10610351-10610356, start after the threshold job.
- `unet_crps_v2_bs32_full`: the same loss on the UNet from `unet_baseline_bs32_full/epoch_099` (control), 1 node,
  BS=4 ACCUM=4; jobs 10610357-10610359.
- Probabilistic target from the paper (diffusion UNet, the only probabilistic baseline): TMP CRPS 0.50 / 0.83 /
  1.09 / 1.28 K, under-dispersive (SSR 0.4-0.8) for every variable except TMP.

## Next

1. Test-2019 evaluation of both CRPS runs (`MODEL=gt_crps` with `TBS=1 MEMBERS=8`, `MODEL=crps_v2`).
2. Rollout fine-tuning (2-4 steps) of the graph transformer, the main remaining gap to Graphcast at 24-72 h.
3. Repair the ERA5-Land copy, then land coupling with multi-step training.
