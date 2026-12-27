# Pipeline gap audit: why our UNet boundary-forcing replication trails the paper

Date: 2026-10-15. Read-only audit of code, data and logs. Scratch copies live under
/local/slurm-job-10396792/claude-560099/ (upstream clone in scratch_audit/, file lists and
extracted reference files in the session scratchpad). Nothing in the repo or data tree was modified.

Question: our deterministic UNet (runs/unet_baseline_bs32, epoch_071) gets test-2019 TMP RMSE
1.75 / 2.87 / 3.92 / 4.47 K at 6 / 24 / 72 / 120 h while the paper (arXiv 2509.00653, Fig. 1)
shows about 1.12 / 1.43 / 1.72 / 1.95 K. HGT500 at 6 h roughly matches (5.1 vs 4.6 m) but the
rollout error grows about twice as fast.

## Verdict

The training set on disk is incomplete. indibench_h5_ori/train holds 20,031 of the 26,300
six-hourly files in the authors' archive (6,269 missing, 23.8 percent, scattered at random over all
years and all four hour slots). The data loader (india_benchmark/datasets/india_dataset.py,
identical to upstream) sorts filenames and treats index-adjacent files as consecutive 6 h steps
without checking timestamps. As a result 42 percent of the training windows the model saw had a
wrong input spacing or a wrong target lead (12, 18, 24, up to 48 h) while still being labelled as
6 h. The model therefore learned a blurred tendency averaged over mixed leads. This explains the
pattern: TMP, which has a strong diurnal cycle, is hurt most (a 12 h "6 h step" has a reversed
diurnal tendency), slowly varying HGT500 is barely hurt at 6 h, and every variable's error compounds
faster over the rollout. Validation and test splits are complete, so the reported test numbers are
honest measurements of a model trained on corrupted targets.

Everything else audited (code, configs, metric definition, orientation, time ordering, LR schedule,
precision, batch size, resume behaviour) is either identical to upstream or a known, intended
addition. A secondary, lower-impact finding is that the norm_params.json in use was recomputed on
the gapped data instead of being the authors' original.

## Evidence-ranked hypotheses

### H1 (high): incomplete train extraction plus index-adjacency assumption in IndiaDataset

Evidence

- unzip -l /burg/glab/users/mck2199/IndiaWeatherBench/indiaweatherbench_h5.zip lists
  indibench_h5/train 26,300 files, val 1,460, test 1,460, plus norm_params.json (29,225 entries,
  329,927,485,151 bytes). The zip is 105,835,768,154 bytes, exactly the size HuggingFace reports for
  tungnd/IndiaWeatherBench/indiaweatherbench_h5.zip, so the archive is the authors' release.
- ls indibench_h5_ori/train gives 20,031 files; comm against the zip listing gives 6,269 missing
  and 0 extra. Per-year counts are 1,095 to 1,132 (expected 1,460 or 1,464); per-slot counts are
  5,033 / 4,963 / 5,035 / 5,000 for _00 / _01 / _02 / _03, so the loss is uniform, not systematic.
- The extraction log /burg/glab/users/mck2199/IndiaWeatherBench/nohup.out (1.17 MB, single
  "Archive:" header) has 22,951 "inflating" lines (20,031 train, 1,460 val, 1,460 test), contains
  no error text, and ends mid-stream on "inflating: indibench_h5/train/2008-10-05_02.h5" with no
  completion summary. unzip extracts in archive order, which is not chronological, so a killed
  unzip leaves random holes. It was never resumed.
- Gap histogram of sorted train filenames (hours between index-adjacent files):
  6 h: 15,258; 12 h: 3,656; 18 h: 843; 24 h: 198; 30 h: 50; 36 h: 19; 42 h: 5; 48 h: 1.
  Fraction of windows with all-6 h spacing: 2 in + 1 out (training) 11,640 / 20,029 = 58.1 percent;
  2 in + 2 out 44.4 percent; 2 in + 4 out 26.3 percent; 2 in + 12 out 3.1 percent. Val and test:
  1,459 of 1,459 gaps are 6 h, so every val and test window is clean.
- IndiaDataset.__getitem__ uses ids = range(idx, idx + n_input_steps + n_output_steps) over
  sorted(glob("*.h5")) with no timestamp check; lead_time and data_freq only change __len__. Upstream
  code is byte-identical, so the authors' code is correct only on a complete directory.
- The training actually ran on this directory: the checkpoint's datamodule hparams give
  root_dir .../data/indibench_h5_ori (symlink to /burg-archive/glab/users/mck2199/IndiaWeatherBench/
  indibench_h5_ori), batch_size 16 on 2 GPUs, and the logs show 626 steps per epoch, which is
  ceil(20,029 / 32). With the full set it would be 822 steps per epoch.
- Physical consistency: TMP has a large diurnal signal, so a mislabelled 12 h step contradicts the
  true 6 h step in sign; HGT500 varies slowly and is affected mainly through error compounding.
  This matches "6 h HGT500 fine, TMP bad everywhere, rollout error grows about 2x faster".

Cheap tests

1. Already done above: time-gap census of the three split directories (pure stdlib, seconds).
2. Fix and verify data (I/O only, submit via sbatch, roughly 1 to 2 h for 70 GB):
   unzip -o indiaweatherbench_h5.zip $(sed 's#^#indibench_h5/train/#' missing_train.txt) -d <staging>
   then move into train/ and re-run the gap census; expect 26,300 files and a single 6 h bin.
   The missing-file list is in the session scratchpad (missing_train.txt) and is reproducible from
   comm -23 <(unzip -l zip | grep train/.*h5 | basename) <(ls train).
3. Guard against recurrence: a one-line assertion in IndiaDataset (or in the sbatch) that
   consecutive filenames differ by exactly data_freq hours, which would have failed on this tree.
4. Confirm the mechanism without a full retrain (1 GPU, under an hour): train the UNet for a few
   epochs twice with identical seeds, once on the gapped tree and once on the clean-window subset
   (or the repaired tree), and compare val/w_rmse_TMP_006h. A large gap at equal steps confirms H1.
5. The decisive test is the retrain on the repaired tree (same settings, 3 chained 12 h segments).

### H2 (low to medium): norm_params.json in use is a recomputation on the gapped data, not the original

Evidence

- md5 of indibench_h5_ori/norm_params.json (46587ec4, written 2025-11-23 19:00) differs from the
  archive's indibench_h5/norm_params.json (87e51f4f, also present on disk as
  indibench_h5/norm_params_original.json). The in-use file equals indibench_h5/norm_params_backup.json.
- mean and std agree to within 0.01 to 0.1 percent (sampling noise from the 24 percent missing files).
- diff_std is inflated because np.diff over disk-adjacent files mixes 6 h and longer steps:
  ratio in-use / original is TMP 1.063, UGRD 1.045, PRMSL 1.082, HGT500 1.162, median over all
  variables about 1.06. A direct recomputation from 60 random clean 6 h pairs and 40 random 12 h
  pairs gives TMP std 5.71 (6 h) vs 7.70 (12 h), HGT500 8.10 vs 10.07, PRMSL 222 vs 321; the
  original json matches the 6 h values (5.80, 8.16, 239) and the in-use json matches a 76 / 24 mix
  (6.25, 8.61, 249 predicted vs 6.16, 9.47, 258 stored). diff_mean also moved (TMP 0.0151 to 0.0063 K).
- lat and lon were regenerated as linspace(6.0, 36.72, 256) and linspace(66.6, 97.25, 256); the
  original has lat 6.12 to 36.72 and lon 66.6 to 97.20 in exact 0.12 degree steps. The paper's text
  quotes 6 to 36.72 N and 66.6 to 97.25 E, so the original json is the authoritative grid.

Impact assessment: in BoundaryForcingModule.predict_step the net output is scaled by diff_std and
offset by diff_mean before being added to the state, and the loss is in normalised state space, so
a 6 to 16 percent rescaling of the output head is absorbed during training; the latitude weight
change is below half a percent. This is not the cause of a 50 percent RMSE gap, but the file should
be restored to the original for fidelity, and it must not be recomputed again from the gapped tree.

Cheap test: diff the two json files (done). For the retrain, point root_dir at a tree whose
norm_params.json is the archive original (indibench_h5/norm_params_original.json is that file).
Do not swap the json under the existing epoch_071 checkpoint; its weights were fitted to the
recomputed diff statistics and would be mis-scaled.

### H3 (low): fewer optimizer steps per epoch

With 20,029 windows the run took 626 steps per epoch, 62,600 in total, against about 822 and
82,200 for the full set at the same 100 epochs and batch 32. About a quarter less optimisation at
the same schedule shape is a minor contributor and disappears with the H1 fix.

## Verified non-issues

Code and configs (item 1)

- diff -r against a fresh shallow clone of github.com/tung-nd/IndiaWeatherBench (HEAD 78855c3,
  2025-05-16): india_benchmark/ differs only in boundary_forcing_module.py (LR schedule sized from
  trainer.estimated_stepping_batches plus a log line), networks/unet.py (latent_dim FiLM path, zero
  initialised, inactive when latent_dim is 0), utils/forecast_metrics.py (appended CRPS and SSR
  functions; lat_weighted_mse and lat_weighted_rmse untouched), plus added files
  boundary_forcing_crps_module.py and three process_era5_land*.py. datasets/, data_processing/
  compute_norm_params.py, lr_scheduler.py, neural_lam/ and all of IndiaWeatherBench/configs/ are
  identical. train_boundary_forcing.py and test_boundary_forcing.py differ only in the IWB_MODULE
  switch and the wandb run-name handling.
- The local UNet instantiated with the paper's Table 2 settings (64 channels, [1, 2, 4], 2 blocks,
  no mid attention, 39 variables, 2 input steps) has 36,089,767 parameters, the same state-dict
  keys and shapes as the upstream class, and produces bit-identical outputs given the same weights
  (max abs diff 0.0). The paper's "30 to 35 M" is approximate for this configuration; it is not a
  divergence from upstream.
- configs/boundary_forcing_unet.yaml differs from upstream only in paths, logger name and
  checkpoint dir. precision bf16-mixed in both. Effective batch 32 (16 per GPU on 2 GPUs,
  accumulate_grad_batches 1), lr 2e-4, betas (0.9, 0.95), weight decay 1e-5, warmup 10, 100
  epochs, monitor val/w_mse_agg, all as in the paper.

Data provenance (item 2)

- HuggingFace dataset tungnd/IndiaWeatherBench exposes five files; indiaweatherbench_h5.zip is
  105,835,768,154 bytes, identical to the local zip. Variable set in the archive: 43 fields plus a
  time string per file; the 39-variable training list matches the paper's description (2 m
  temperature, 10 m u and v, mean sea level pressure, HGT, TMP, UGRD, VGRD, RH at 925, 850, 700,
  600, 500, 250 and 50 hPa).
- The _ori train files were rewritten in place on 2025-11-29 (size 12,868,112 vs 11,291,152 in the
  archive; six ERA5-Land fields lai_hv, lai_lv, slhf, sshf, swvl1, swvl2 appended; 648 of 1,460 val
  files likewise; all 1,460 test files are pristine). For a train file and a test file extracted
  from the zip, all 39 training arrays are bit-identical to the on-disk copies, so the augmentation
  did not alter the original fields.

Evaluation semantics (item 3)

- Paper appendix 9.2 defines RMSE as the latitude-weighted mean over the full H x W grid with
  weights proportional to cos(latitude); the released lat_weighted_rmse implements exactly that
  and is unchanged in our tree. The boundary ring (zero error under boundary forcing) is included
  in both, so our numbers are on the same footing as Fig. 1. Test uses 2019, 2 input steps, 6 h
  steps, every 6 h initial time, autoregressive rollout; our test log shows 180 batches of 8 over
  1,439 twenty-step windows.

Orientation (item 4)

- norm_params lat is ascending 6 to 36.72, lon ascending 66.6 to 97.25. In the h5 arrays row 0 is
  the warm southern ocean (TMP row mean about 300 K, MTERH about 2 m) and row 255 is the cold
  Himalayan north (TMP row mean 254 to 282 K, MTERH row mean 3,481 m, maximum 5,804 m); the coldest
  row is 246 to 248; MTERH at the index of (30 N, 85 E) is 5,500 m. Array row index therefore
  increases with latitude, consistent with the lat vector used for weighting.

Time handling (item 5)

- Sorted filename order equals chronological order in all three splits (asserted). The embedded
  time dataset confirms _00, _01, _02, _03 are 00, 06, 12, 18 UTC (checked on four files). Val and
  test have 1,460 files each with all 1,459 gaps equal to 6 h. Train has 6,268 gaps longer than 6 h
  (see H1).

Training procedure (item 7)

- Scheduler state inside epoch_071.ckpt: warmup 6,260 steps, total 62,600 steps, last_epoch 45,072,
  LR 4.41e-5 at epoch 71, consistent with 10 warmup and 100 total epochs at 626 steps per epoch.
  The pre-fix formula len(train_dataloader()) / (num_devices * num_nodes) equals the per-rank step
  count when accumulate_grad_batches is 1, so this run's schedule was correct even though it
  predates the 2026-10-13 fix.
- Resumes were continuous: segment logs cover epochs 0 to 43, 43 to 87 and 87 to 99; the fourth
  chained job exited immediately at max_epochs. Scheduler and optimizer state are restored from
  last.ckpt. best val/w_mse_agg 0.0525 at epoch 71; val plateaued from about epoch 45 (0.056 at 42,
  0.0536 at 86, 0.0537 at 99), as expected when the targets themselves are noisy.

## Recommended order of work

1. Re-extract the 6,269 missing train files from the archive (sbatch, I/O only), verify 26,300
   files and a single 6 h gap bin. Optionally add the consecutive-timestamp assertion.
2. Use the archive's norm_params.json (indibench_h5/norm_params_original.json) with the repaired
   tree. Do not recompute from disk-adjacent diffs unless the tree is complete.
3. Retrain unet_baseline with unchanged settings (now 822 steps per epoch) and re-test. The
   GraphLAM and CRPS runs were trained on the same tree and inherit the same defect; the CRPS
   fine-tune was initialised from epoch_071.
4. If the gap persists after step 3, the remaining differences are the authors' unreported
   details (seed, data order), not anything found in this audit.
