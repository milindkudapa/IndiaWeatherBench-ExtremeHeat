"""Collect test-2019 metrics from test_replication.sbatch logs into results/test2019_replication.{json,md}.
Usage: python collect_test_results.py logs/test_rep_<jobid>.out [...]
"""
import json, re, sys, pathlib

# arXiv 2509.00653 Fig. 1 (boundary forcing), read off the plots, approximate; see results/paper_reference_numbers.md.
# Leads 6/24/48/72/96/120 h; None = not read. HGT500 converted from m2/s2 to m (/9.81).
_ = None
PAPER = {
    "TMP":      {"paper UNet": [1.12, 1.43, 1.6, 1.72, 1.85, 1.95], "paper Graphcast": [0.95, 1.18, _, 1.47, _, 1.70],
                 "paper Stormer": [1.03, 1.28, _, 1.57, _, 1.78]},
    "PRMSL":    {"paper UNet": [63, 90, 105, 115, 128, 135], "paper Graphcast": [57, 80, _, 108, _, 125],
                 "paper Stormer": [58, 76, _, 104, _, 124]},
    "HGT500_m": {"paper UNet": [4.6, 7.6, 10.0, 11.7, 13.3, 14.3], "paper Graphcast": [4.28, 6.73, _, 10.7, _, 12.0],
                 "paper Stormer": [4.08, 6.12, _, 8.97, _, 10.19]},
    "UGRD":     {"paper UNet": [0.83, 1.12, 1.25, 1.32, 1.38, 1.50], "paper Graphcast": [0.80, 1.08, _, 1.27, _, 1.40],
                 "paper Stormer": [0.81, 1.06, _, 1.25, _, 1.37]},
}
LEADS = ["006h", "024h", "048h", "072h", "096h", "120h"]
root = pathlib.Path(__file__).resolve().parent.parent / "results"
jp, mp = root / "test2019_replication.json", root / "test2019_replication.md"
res = json.loads(jp.read_text()) if jp.exists() else {}

for log in sys.argv[1:]:
    d = pathlib.Path(log).read_bytes().decode("utf8", "ignore")
    tag = re.search(r"TAG=(\S+)", d).group(1)
    res[tag] = {k: float(v) for k, v in re.findall(r"test/(\w+)[^\n\d-]*(-?[0-9.]+(?:e-?\d+)?|nan|inf)", d)}
jp.write_text(json.dumps(res, indent=1))

out = ["# Test 2019 RMSE, paper-setting retrains (batch 32, lr 2e-4, 100 ep, best-val ckpt; 20-step rollout, lat-weighted)", "",
       "Authors = UNet boundary forcing, read off Fig. 1 of arXiv 2509.00653 (approximate). HGT500 in m.", ""]
for var, refs in PAPER.items():
    key = "HGT500" if var == "HGT500_m" else var
    out += [f"## {var}", "", "| model | " + " | ".join(LEADS) + " |", "|---" * 7 + "|"]
    out += [f"| {name} (approx) | " + " | ".join("-" if v is None else str(v) for v in vals) + " |" for name, vals in refs.items()]
    for tag, m in res.items():
        out.append(f"| {tag} | " + " | ".join(f"{m[f'w_rmse_{key}_{l}']:.2f}" if f"w_rmse_{key}_{l}" in m else "-" for l in LEADS) + " |")
    out.append("")

def section(title, prefixes, note):
    """One table per metric prefix (<prefix>_<lead>); only runs whose log has all 6 leads get a row."""
    rows = []
    for p in prefixes:
        runs = [(tag, m) for tag, m in res.items() if all(f"{p}_{l}" in m for l in LEADS)]
        if not runs:
            continue
        rows += [f"## {p}", "", "| model | " + " | ".join(LEADS) + " |", "|---" * 7 + "|"]
        rows += [f"| {tag} | " + " | ".join(f"{m[f'{p}_{l}']:.3g}" for l in LEADS) + " |" for tag, m in runs]
        rows.append("")
    return [f"# {title}", "", note, ""] + rows if rows else []

VARS = ["TMP", "PRMSL", "HGT500", "UGRD"]
out += section("Test 2019 CRPS (ensemble runs)", [f"crps_{v}" for v in VARS],
               "Lat-weighted CRPS of the test ensemble (members = MEMBERS in test_replication.sbatch, default 16); same units as RMSE.")
out += section("Test 2019 spread/skill ratio", [f"ssr_{v}" for v in VARS],
               "Ensemble spread / RMSE of the ensemble mean; 1 = calibrated, <1 under-dispersive.")
out += section("Test 2019 heat extremes (TMP)", ["twcrps_TMP", "brier_TMP_gt40", "brier_TMP_gt45"],
               "Threshold-weighted CRPS above the per-pixel train q95 of TMP, and Brier scores for TMP > 40 C / > 45 C.")
mp.write_text("\n".join(out))
print(mp.read_text())
