# IndiaWeatherBench paper reference numbers (arXiv 2509.00653)

Read off the figures by eye on 2026-10-18 (Fig. 1 boundary forcing; Figs. 9 and 10 diffusion UNet).
Approximate to about one grid tick. Test year 2019. Lead times 6 / 24 / 72 / 120 h.
HGT500 in the paper is geopotential in m2/s2; our logs store height in m, so multiply ours by 9.81.

## Deterministic RMSE, boundary forcing (Fig. 1)

| variable | UNet | Graphcast | Stormer |
|---|---|---|---|
| TMP (K) | 1.12 / 1.43 / 1.72 / 1.95 | 0.95 / 1.18 / 1.47 / 1.70 | 1.03 / 1.28 / 1.57 / 1.78 |
| PRMSL (Pa) | 63 / 90 / 115 / 135 | 57 / 80 / 108 / 125 | 58 / 76 / 104 / 124 |
| HGT500 (m2/s2) | 45 / 75 / 115 / 140 | 42 / 66 / 105 / 118 | 40 / 60 / 88 / 100 |
| UGRD (m/s) | 0.83 / 1.12 / 1.32 / 1.50 | 0.80 / 1.08 / 1.27 / 1.40 | 0.81 / 1.06 / 1.25 / 1.37 |

All four paper models were constrained to 25-30M parameters (Sec. 5). Our graph transformer has 59.4M.

## Probabilistic, diffusion UNet with boundary forcing (Figs. 9, 10)

The only probabilistic model in the paper.

| variable | CRPS | SSR |
|---|---|---|
| TMP (K) | 0.50 / 0.83 / 1.09 / 1.28 | 1.30 / 1.05 / 0.98 / 0.94 |
| PRMSL (Pa) | 40 / 92 / 178 / 243 | 0.67 / 0.51 / 0.45 / 0.41 |
| UGRD (m/s) | 0.46 / 0.57 / 0.74 / 0.88 | 0.82 / 0.77 / 0.69 / 0.64 |

The paper notes the ensemble is under-dispersive for all variables except TMP. Its HGT500 CRPS axis
(2.4 to 17 m2/s2) is inconsistent with the HGT500 RMSE axis (40 to 140 m2/s2) and is not used here.
