#!/burg-archive/home/mck2199/ML-Project/venv/bin/python
"""Poll SLURM jobs and print a summary of each one as it finishes.
Usage: python replication/scripts/watch_jobs.py JOBID[:label] ...   (polls every 5 min, exits when all are done)
For each finished job: state, elapsed, node, errors (Traceback/OOM), the LR schedule line, the last progress
line, and the last validation/test metrics found in the log."""
import re, subprocess, sys, time, glob
L = "/burg-archive/home/mck2199/ML-Project/replication/logs"
KEYS = ["val/w_mse_agg", "val/crps_agg", "val/w_rmse_TMP_006h", "val/w_rmse_TMP_072h", "val/crps_TMP_006h", "val/ssr_TMP_006h"]

ACTIVE = ("PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "REQUEUED", "SUSPENDED")

def state(j):
    """(state, elapsed, nodes) of a job; for an array job: still active while any task is, else the worst state.
    squeue is authoritative while the job is queued or running (sacct can briefly return a stale record)."""
    q = subprocess.run(["squeue", "-h", "-j", j, "-o", "%T|%M|%N"], capture_output=True, text=True).stdout.strip()
    if q:
        st, el, node = q.splitlines()[0].split("|")
        return [st, el, node]
    out = subprocess.run(["sacct", "-j", j, "-X", "-n", "-o", "State,Elapsed,NodeList", "-P"], capture_output=True, text=True).stdout.strip()
    rows = [r.split("|") for r in out.splitlines() if r.strip()]
    if not rows:
        return ["UNKNOWN", "", ""]
    states = [r[0].split()[0] for r in rows]
    for s in ACTIVE:
        if s in states:
            return [s, rows[0][1], rows[0][2]]
    bad = [s for s in states if s != "COMPLETED"]
    summary = f"{bad[0]} ({len(bad)}/{len(rows)} tasks not COMPLETED)" if bad else ("COMPLETED" if len(rows) == 1 else f"COMPLETED ({len(rows)} tasks)")
    return [summary, rows[0][1], rows[0][2]]

def summarize(j, label):
    st, el, node = state(j)
    print(f"== {label} ({j}): {st} {el} {node}")
    outs = glob.glob(f"{L}/*_{j}.out") + glob.glob(f"{L}/*_{j}_*.out")
    errs = glob.glob(f"{L}/*_{j}.err") + glob.glob(f"{L}/*_{j}_*.err")
    txt = "".join(open(p, "rb").read().decode("utf8", "ignore") for p in outs)
    err = "".join(open(p, "rb").read().decode("utf8", "ignore") for p in errs)
    for m in re.finditer(r"(Traceback[\s\S]{0,500}|.*OutOfMemory.*|.*RuntimeError.*)", err):
        print("  ERROR:", m.group(0)[:500].replace("\n", "\n  ")); break
    for line in re.findall(r"(LR schedule:.*|Initialised.*|GPUMEM.*)", err + txt)[:2]:
        print("  ", line.strip()[:200])
    mem = re.findall(r"GPUMEM \S+ (\d+) MiB", txt)
    if mem: print("   max GPUMEM MiB", max(map(int, mem)))
    prog = re.findall(r"Epoch (\d+): +(\d+)%[^\[]*\[([^\]]*it/s)", txt[-3000000:])
    if prog: print("   last progress", prog[-1])
    tail = txt[-3000000:]
    vals = {k: (re.findall(re.escape(k) + r"=([0-9.eE+-]+)", tail) or ["?"])[-1] for k in KEYS}
    print("  ", {k.split("/")[1]: v for k, v in vals.items() if v != "?"})
    tests = re.findall(r"test/(w_rmse_TMP_(?:006|024|072|120)h|crps_TMP_(?:006|120)h|ssr_TMP_024h)\D+?([0-9.]+)", txt)
    if tests: print("   test:", dict(tests))

jobs = [a.split(":") if ":" in a else (a, a) for a in sys.argv[1:]]
pending = {j: lab for j, lab in jobs}
while pending:
    for j in list(pending):
        if state(j)[0] not in ACTIVE + ("UNKNOWN",):
            summarize(j, pending.pop(j))
    if pending:
        time.sleep(300)
print("all done")
