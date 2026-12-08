"""Regenerate the paper's figures: run the computations behind each requested figure, then plot it.

  python scripts/make_figures.py                     # all nine figures, compute + plot (hours)
  python scripts/make_figures.py 2 3                 # only Figs. 2 and 3
  python scripts/make_figures.py 4-9 --plot-only     # replot from the results already on disk (minutes)
  python scripts/make_figures.py 7 9 --dry-run       # print the plan: jobs, dependencies, measured times

Figures are given as numbers or ranges (1-9, default: all). Options:
  --plot-only       skip the computations and plot from results/ (fails early if an input is missing)
  --dry-run         print the plan and exit; nothing is run or moved
  --max-procs N     most cores in use at once, counting a 4-thread job as 4 (default: cores - 2,
                    and at most free memory / 0.9 GB)
  --min-free-mb M   start a job only if M MB of memory stay free after it (default 1000)

What each figure runs (logs in logs/make_figures/<job>.log):
  1     plot_fig1.py
  2     fig2_gradcheck.py --sigma 1 --eps_q 1e-14 (4 threads), then plot_sod.py fig2
  3     fig3_sod_inverse.py (4 threads), then plot_sod.py fig3
  4, 5  the 16-target campaign (campaign_bounded.py 0..15), then plot_implosion.py --figs 4 / 5
  6     nn_pretrain.py sweep_gauss (GPU if present), the 12 runs of results/nn_sweep_jobs.txt,
        then plot_nn.py fig6
  7     nn_pretrain.py fig7 (GPU if present), the 3 runs of results/nn_fig7_jobs.txt, then
        plot_nn.py fig7, which also picks the circled pulses (results/nn_circled.json)
  8     as 7, then plot_nn.py fig8
  9     as 7, then the 4 fine-tuning runs from the circled pulses, then plot_nn.py fig9
Figs. 4 and 5 share the campaign. Asking for 8 or 9 without --plot-only recomputes and replots
Fig. 7 too, because their pulses are picked from the Fig. 7 runs.

Before a computation runs, its previous outputs are moved to results/_previous/<step>/
(replacing what was there), so a rerun never appends to old files and one generation of
results can be restored by moving them back. Every simulation runs on the CPU, one pinned core
per job (the GPU is far slower for the solver, README); only pretraining uses the GPU.
Exit status: 0 if every job succeeded, 1 otherwise (failed jobs and the jobs that depended on
them are listed at the end). Ctrl-C stops all running jobs.

Linux only: jobs are pinned with taskset and the memory gate reads /proc/meminfo. On other
systems --dry-run still prints the plan; anything else stops with a message. A job that can
never start (it needs more cores than --max-procs or the machine allows; the Sod jobs of
Figs. 2-3 need 4) stops the run before any existing output is moved. Pretrained networks
(results/nn_pretrained/) are moved to results/_previous/ like the other outputs before
nn_pretrain.py rewrites them. Run from any directory; jobs run in the project directory.
"""
import argparse
import glob
import json
import os
import platform
import shlex
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PY = sys.executable
LOGS = os.path.join(ROOT, "logs", "make_figures")
PREV = os.path.join(ROOT, "results", "_previous")
SINGLE_THREAD = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"


@dataclass
class Job:
    name: str
    cmd: object                   # argv list, or a callable returning one (evaluated at launch)
    deps: list = field(default_factory=list)
    threads: int = 1              # cores reserved (pinned with taskset)
    mem_mb: int = 900             # memory budget used by the launch gate
    gpu: bool = False             # may use the GPU (at most one such job at a time)
    est: str = ""                 # measured duration, for the plan
    prio: int = 0                 # higher starts first among ready jobs
    status: str = "pending"       # pending, running, ok, failed, skipped
    proc: object = None
    cores: list = field(default_factory=list)
    t0: float = 0.0
    rc: object = None


def py(script, *args):
    return [PY, os.path.join("scripts", script), *map(str, args)]


def nn_jobs(jobfile):
    """(name, argv) for each line of an nn_optimize job file."""
    out = []
    for line in open(os.path.join(ROOT, jobfile)):
        if line.strip() and not line.startswith("#"):
            a = shlex.split(line)
            out.append((a[a.index("--name") + 1], py("nn_optimize.py", *a)))
    return out


def fig9_cmd(j):
    """Fine-tuning run j (0-3) from the circled pulses picked by plot_nn.py fig7."""
    def cmd():
        circled = json.load(open(os.path.join(ROOT, "results", "nn_circled.json")))
        # paths relative to the project directory (the jobs run there); older files held absolute ones
        par = [os.path.relpath(c["params"], ROOT) if os.path.isabs(c["params"]) else c["params"] for c in circled]
        lines = [f"--name fig9_pulse{k+1} --family {c['run'].split('_')[1]} --seed 0 "
                 f"--init_params {par[k]} --iters 300 --lr 1e-4 --decay_steps 300 "
                 f"--lam_ramp 0.1 10 100 --save_params 0 --outdir results/nn" for k, c in enumerate(circled)]
        with open(os.path.join(ROOT, "results", "nn_fig9_jobs.txt"), "w") as f:
            f.write("\n".join(lines) + "\n")
        return py("nn_optimize.py", *shlex.split(lines[j]))
    return cmd


# Outputs of each computation, moved to results/_previous/<step>/ before it reruns.
OUTPUTS = {
    "fig2": ["results/fig2_sigma1_eps14.npz"],
    "fig3": ["results/fig3.npz"],
    "campaign": ["results/campaign_v3/*"],
    "sweep": ["results/nn_sweep/*", "results/nn_pretrained/gauss_s0_w*_d*.*",
              "results/nn_pretrained/summary_sweep_gauss.npy"],
    "fig7": ["results/nn/fig7_*", "results/nn_circled.json",
             *(f"results/nn_pretrained/{f}_s0_w256_d6{x}" for f in ("picket", "gauss", "rect")
               for x in (".eqx", "_target.npy")),
             "results/nn_pretrained/summary_fig7.npy"],
    "fig9": ["results/nn/fig9_*", "results/nn_fig9_jobs.txt"],
}
# Inputs each plot needs (checked with --plot-only).
PLOT_INPUTS = {
    2: ["results/fig2_sigma1_eps14.npz"], 3: ["results/fig3.npz"],
    4: ["results/campaign_v3/target_*.jsonl"], 5: ["results/campaign_v3/target_*_theta.npz"],
    6: ["results/nn_sweep/sweep_w*_d*.npz"], 7: ["results/nn/fig7_*.npz"],
    8: ["results/nn_circled.json", "results/nn/fig7_*.npz"],
    9: ["results/nn_circled.json", "results/nn/fig9_pulse*.npz"],
}


def build(figs, plot_only):
    jobs, steps = {}, set()

    def add(job):
        jobs.setdefault(job.name, job)

    need7 = not plot_only and (figs & {7, 8, 9})
    if not plot_only:
        if 2 in figs:
            steps.add("fig2")
            add(Job("fig2_gradcheck", py("fig2_gradcheck.py", "--sigma", 1, "--eps_q", "1e-14",
                                         "--out", "results/fig2_sigma1_eps14.npz"),
                    threads=4, mem_mb=3000, est="15 min on 4 cores (26 min on a busy machine)", prio=5))
        if 3 in figs:
            steps.add("fig3")
            add(Job("fig3_sod_inverse", py("fig3_sod_inverse.py"), threads=4, mem_mb=1500,
                    est="11 min on 4 cores", prio=5))
        if figs & {4, 5}:
            steps.add("campaign")
            for i in range(16):
                add(Job(f"campaign_{i:02d}", py("campaign_bounded.py", i), mem_mb=900, prio=8,
                        est="1.3-1.5 h (quiet machine); 3-4 h at 2x oversubscription"))
        if 6 in figs:
            steps.add("sweep")
            add(Job("pretrain_sweep", py("nn_pretrain.py", "sweep_gauss"), gpu=True, threads=2,
                    mem_mb=2500, est="17 min on the GPU (12 networks)", prio=6))
            for name, cmd in nn_jobs("results/nn_sweep_jobs.txt"):
                add(Job(name, cmd, deps=["pretrain_sweep"], est="2-22 min", prio=4))
        if need7:
            steps.add("fig7")
            add(Job("pretrain_fig7", py("nn_pretrain.py", "fig7"), gpu=True, threads=2, mem_mb=2500,
                    est="~3 min on the GPU (3 networks)", prio=10))
            for name, cmd in nn_jobs("results/nn_fig7_jobs.txt"):
                add(Job(name, cmd, deps=["pretrain_fig7"], est="80-84 min at 2x oversubscription", prio=10))
    fig7_runs = [n for n in jobs if n.startswith("fig7_")]
    camp = [n for n in jobs if n.startswith("campaign_")]
    sweep = [n for n in jobs if n.startswith("sweep_")]
    plots = {
        1: Job("plot_fig1", py("plot_fig1.py"), est="seconds"),
        2: Job("plot_fig2", py("plot_sod.py", "fig2"), deps=[n for n in ["fig2_gradcheck"] if n in jobs], est="seconds"),
        3: Job("plot_fig3", py("plot_sod.py", "fig3"), deps=[n for n in ["fig3_sod_inverse"] if n in jobs], est="seconds"),
        4: Job("plot_fig4", py("plot_implosion.py", "--figs", 4), deps=camp, est="seconds"),
        5: Job("plot_fig5", py("plot_implosion.py", "--figs", 5), deps=camp, est="~3 min (replays the best design)"),
        6: Job("plot_fig6", py("plot_nn.py", "fig6"), deps=sweep, est="seconds"),
        # new Fig. 7 runs need new picks (--repick); --plot-only reuses results/nn_circled.json
        7: Job("plot_fig7", py("plot_nn.py", "fig7", *(["--repick"] if need7 else [])), deps=fig7_runs,
               est="seconds", prio=10),
        8: Job("plot_fig8", py("plot_nn.py", "fig8"), deps=["plot_fig7"] if need7 else [], est="~5 min (4 simulations)"),
        9: Job("plot_fig9", py("plot_nn.py", "fig9"), deps=[], est="~5 min (4 simulations)"),
    }
    if not plot_only and 9 in figs:
        steps.add("fig9")
        for j in range(4):
            add(Job(f"fig9_pulse{j+1}", fig9_cmd(j), deps=["plot_fig7"],
                    est="90-94 min at 2x oversubscription", prio=9))
        plots[9].deps = [f"fig9_pulse{j+1}" for j in range(4)]
    for f in sorted(figs | ({7} if need7 else set())):
        add(plots[f])
    return jobs, steps


def mem_available_mb():
    """MemAvailable in MB, or None where /proc/meminfo does not exist (not Linux)."""
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    except OSError:
        return None
    return None


def platform_problem():
    """Why jobs cannot be launched here, or None."""
    if platform.system() != "Linux":
        return (f"make_figures.py runs jobs only on Linux (it pins them with taskset and reads "
                f"/proc/meminfo); this is {platform.system()}. --dry-run lists the commands, "
                f"which can be run by hand from the project directory.")
    if shutil.which("taskset") is None:
        return "make_figures.py needs taskset (util-linux) to pin jobs to cores; it was not found."
    if mem_available_mb() is None:
        return "make_figures.py needs /proc/meminfo (MemAvailable) for its memory gate; it was not readable."
    return None


def impossible_jobs(jobs, max_procs, ncpu):
    """Jobs that could never start: more threads than the core limit allows."""
    limit = min(max_procs, ncpu - 1)            # core 0 is left free
    return [(j.name, j.threads, limit) for j in jobs.values() if j.threads > limit]


def print_plan(jobs, steps, plot_only, max_procs):
    print(f"plan: {len(jobs)} jobs, at most {max_procs} cores in use at once"
          + (" (plot only)" if plot_only else ""))
    for s in sorted(steps):
        moved = [m for pat in OUTPUTS[s] for m in glob.glob(os.path.join(ROOT, pat))]
        print(f"  before step '{s}': move {len(moved)} existing outputs to results/_previous/{s}/")
    for j in jobs.values():
        cmd = j.cmd if isinstance(j.cmd, list) else ["<built at launch from results/nn_circled.json>"]
        py_shown = os.path.relpath(PY, ROOT) if not os.path.relpath(PY, ROOT).startswith("..") else PY
        shown = " ".join(py_shown if c == PY else c for c in cmd)
        dep = f"  after {', '.join(j.deps[:3])}{' ...' if len(j.deps) > 3 else ''}" if j.deps else ""
        print(f"  {j.name:22s} [{j.est}]{dep}\n      {shown}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("figs", nargs="*", default=["1-9"], help="figure numbers or ranges, e.g. 2 4-6")
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-procs", type=int, default=None)
    ap.add_argument("--min-free-mb", type=int, default=1000)
    a = ap.parse_args()
    figs = set()
    for tok in a.figs:
        lo, _, hi = tok.partition("-")
        rng = range(int(lo), int(hi or lo) + 1)
        if not set(rng) <= set(range(1, 10)):
            ap.error(f"figures are 1-9, got {tok}")
        figs |= set(rng)

    ncpu = os.cpu_count()
    mem = mem_available_mb()
    max_procs = a.max_procs or max(1, min(ncpu - 2, ((mem if mem is not None else 10**9) - a.min_free_mb) // 900))
    jobs, steps = build(figs, a.plot_only)
    print_plan(jobs, steps, a.plot_only, max_procs)
    bad = impossible_jobs(jobs, max_procs, ncpu)
    for name, need, limit in bad:
        print(f"cannot run {name}: it needs {need} cores, but at most {limit} can be used here "
              f"({ncpu} cores, core 0 left free, --max-procs {max_procs}; without --max-procs the limit is "
              f"min(cores - 2, (free memory - --min-free-mb) / 900 MB))")
    if a.dry_run:
        return 0
    why = platform_problem()
    if why:
        print(why)
        return 2
    if bad:
        print("nothing was run or moved")
        return 2
    if a.plot_only:
        missing = [(f, p) for f in sorted(figs) for p in PLOT_INPUTS.get(f, [])
                   if not glob.glob(os.path.join(ROOT, p))]
        if missing:
            for f, p in missing:
                print(f"missing input for Fig. {f}: {p}")
            return 1
    for s in sorted(steps):                         # move old outputs aside
        dest = os.path.join(PREV, s)
        shutil.rmtree(dest, ignore_errors=True)
        os.makedirs(dest)
        for pat in OUTPUTS[s]:
            for m in glob.glob(os.path.join(ROOT, pat)):
                shutil.move(m, os.path.join(dest, os.path.basename(m)))
    os.makedirs(LOGS, exist_ok=True)

    free_cores = list(range(1, ncpu))               # core 0 left to the desktop
    t_start, last_status = time.time(), time.time()
    last_wait, last_wait_t = "", 0.0

    def stop_all(*_):
        for j in jobs.values():
            if j.status == "running":
                j.proc.terminate()
        print("\ninterrupted: running jobs terminated")
        sys.exit(130)
    signal.signal(signal.SIGINT, stop_all)
    signal.signal(signal.SIGTERM, stop_all)

    def launch(j):
        j.cores = [free_cores.pop(0) for _ in range(j.threads)]
        env = dict(os.environ)
        if j.gpu:
            env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        else:
            env["JAX_PLATFORMS"] = "cpu"
            if j.threads == 1:
                env["XLA_FLAGS"] = SINGLE_THREAD
        argv = j.cmd() if callable(j.cmd) else j.cmd
        log = open(os.path.join(LOGS, j.name + ".log"), "w")
        j.proc = subprocess.Popen(["taskset", "-c", ",".join(map(str, j.cores)), *argv], cwd=ROOT,
                                  env=env, stdout=log, stderr=subprocess.STDOUT)
        j.status, j.t0 = "running", time.time()
        print(f"[{(time.time()-t_start)/60:6.1f} min] start {j.name} (cores {j.cores})", flush=True)

    while True:
        for j in jobs.values():                     # reap finished jobs
            if j.status == "running" and j.proc.poll() is not None:
                j.rc = j.proc.returncode
                j.status = "ok" if j.rc == 0 else "failed"
                free_cores.extend(j.cores)
                why = "" if j.rc == 0 else (" (killed by signal 9: out of memory? see journalctl -k)"
                                            if j.rc == -9 else f" (exit {j.rc}; see logs/make_figures/{j.name}.log)")
                print(f"[{(time.time()-t_start)/60:6.1f} min] {j.status:6s} {j.name} after "
                      f"{(time.time()-j.t0)/60:.1f} min{why}", flush=True)
        for j in jobs.values():                     # skip jobs whose dependencies failed
            if j.status == "pending" and any(jobs[d].status in ("failed", "skipped") for d in j.deps):
                j.status = "skipped"
                print(f"skip   {j.name} (a dependency failed)")
        running = [j for j in jobs.values() if j.status == "running"]
        ready = sorted((j for j in jobs.values() if j.status == "pending"
                        and all(jobs[d].status == "ok" for d in j.deps)), key=lambda j: -j.prio)
        if not running and not ready:
            break
        warming = sum(j.mem_mb for j in running if time.time() - j.t0 < 120)   # memory not yet claimed
        waiting = []
        for j in ready:
            if sum(r.threads for r in running) + j.threads > max_procs or len(free_cores) < j.threads:
                waiting.append(f"{j.name} (needs {j.threads} cores; {sum(r.threads for r in running)} of "
                               f"{max_procs} in use)")
                continue
            if j.gpu and any(r.gpu for r in running):
                waiting.append(f"{j.name} (GPU busy)")
                continue
            if mem_available_mb() - warming - j.mem_mb < a.min_free_mb and running:
                waiting.append(f"{j.name} (needs {j.mem_mb} MB; {mem_available_mb() - warming} MB free "
                               f"after starting jobs, --min-free-mb {a.min_free_mb})")
                continue
            launch(j)
            running.append(j)
            warming += j.mem_mb
        if waiting and not running:             # cannot happen after impossible_jobs(); never spin silently
            print("no job can start:", "; ".join(waiting))
            break
        msg = "; ".join(waiting[:3]) + (f" and {len(waiting) - 3} more" if len(waiting) > 3 else "")
        if waiting and (msg != last_wait or time.time() - last_wait_t > 600):
            print(f"[{(time.time()-t_start)/60:6.1f} min] waiting: {msg}", flush=True)
            last_wait, last_wait_t = msg, time.time()
        if time.time() - last_status > 600:
            n = {s: sum(j.status == s for j in jobs.values()) for s in ("ok", "running", "pending", "failed")}
            print(f"[{(time.time()-t_start)/60:6.1f} min] status {n}, free memory {mem_available_mb()} MB", flush=True)
            last_status = time.time()
        time.sleep(2)

    bad = [j for j in jobs.values() if j.status != "ok"]
    print(f"done in {(time.time()-t_start)/60:.1f} min: {len(jobs) - len(bad)} of {len(jobs)} jobs succeeded")
    for j in bad:
        print(f"  {j.status}: {j.name}")
    if not bad and figs & set(range(2, 10)):
        subprocess.run([PY, os.path.join("scripts", "summarize.py")], cwd=ROOT)   # prints the results table
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
