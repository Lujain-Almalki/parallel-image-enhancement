"""ARTI 503 Group 2 - Stage 3: turn the CSV files written by parallel_benchmark.cpp into paper tables and figures.
Usage:  python analyze_results.py results/        (folder with one or more *.csv files; lines starting with # are metadata)
Needs:  pip install pandas matplotlib
Output (in <folder>/analysis/): summary_<machine>_<schedule>.csv, speedup_<machine>.png, efficiency_<machine>.png,
        stages_<machine>.png, schedule_<machine>.csv, correctness_report.txt
"""
import sys, glob, os, io
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

folder = sys.argv[1] if len(sys.argv) > 1 else "results"
out = os.path.join(folder, "analysis"); os.makedirs(out, exist_ok=True)
frames, meta = [], []
for f in sorted(glob.glob(os.path.join(folder, "*.csv"))):
    lines = open(f, encoding="utf-8", errors="ignore").read().splitlines()
    meta += [f"[{os.path.basename(f)}] {l}" for l in lines if l.startswith("#")]
    data = [l for l in lines if not l.startswith("#") and l.strip()]
    df = pd.read_csv(io.StringIO("\n".join(data))); df["file"] = os.path.basename(f); frames.append(df)
if not frames: sys.exit("No CSV files found in " + folder)
df = pd.concat(frames, ignore_index=True)
par = df[df.version == "parallel"].copy()
report = ["Correctness report", "=================="]
bad = par[par.correct != "YES"]
report.append("ALL parallel configurations matched the sequential output." if bad.empty else "MISMATCHES FOUND:\n" + bad.to_string())
report += ["", "Machine metadata", "----------------"] + meta
open(os.path.join(out, "correctness_report.txt"), "w", encoding="utf-8").write("\n".join(report))

for machine, g in df.groupby("machine"):
    seq = g[g.version == "sequential"].groupby("size")[["median_s", "count_s", "cdf_s", "map_s", "total_s"]].mean()
    for sched, p in par[par.machine == machine].groupby("schedule"):
        t = p[["size", "threads", "total_s", "total_sd", "total_min_s", "speedup", "efficiency", "speedup_min", "correct"]].copy()
        t["seq_total_s"] = t["size"].map(seq["total_s"])
        t.sort_values(["size", "threads"]).to_csv(os.path.join(out, f"summary_{machine}_{sched}.csv"), index=False)
    ps = par[(par.machine == machine) & (par.schedule == "static")]
    if ps.empty: ps = par[par.machine == machine]
    for col, name, ylabel in [("speedup", "speedup", "Speed-up"), ("efficiency", "efficiency", "Efficiency")]:
        fig, ax = plt.subplots(figsize=(5.6, 3.6), dpi=200)
        for size, s in ps.groupby("size"):
            s = s.sort_values("threads"); ax.plot(s.threads, s[col], "o-", label=f"{size}x{size}")
        if col == "speedup":
            th = sorted(ps.threads.unique()); ax.plot(th, th, "--", color="gray", label="ideal")
        else: ax.axhline(1, ls="--", color="gray")
        ax.set_xlabel("OpenMP threads"); ax.set_ylabel(ylabel); ax.set_title(machine); ax.legend(frameon=False, fontsize=8)
        fig.tight_layout(); fig.savefig(os.path.join(out, f"{name}_{machine}.png")); plt.close()
    big = ps["size"].max(); b = ps[ps["size"] == big].sort_values("threads")
    rows = [("seq", seq.loc[big])] + [(f"{int(r.threads)}T", r) for _, r in b.iterrows()]
    fig, ax = plt.subplots(figsize=(5.6, 3.6), dpi=200); bottom = [0] * len(rows)
    for col, lab in [("median_s", "median"), ("count_s", "counting"), ("cdf_s", "CDF+LUT"), ("map_s", "mapping")]:
        vals = [r[col] for _, r in rows]; ax.bar([n for n, _ in rows], vals, bottom=bottom, label=lab); bottom = [x + y for x, y in zip(bottom, vals)]
    ax.set_ylabel("Mean time (s)"); ax.set_title(f"{machine}: stage breakdown, {big}x{big}"); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out, f"stages_{machine}.png")); plt.close()
    sc = par[par.machine == machine]
    if sc.schedule.nunique() > 1:
        sc.groupby(["size", "threads", "schedule", "chunk"])[["total_s", "total_sd", "speedup", "efficiency"]].mean().to_csv(os.path.join(out, f"schedule_{machine}.csv"))
print("Done. Results in", out)
