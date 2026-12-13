"""Scaling benchmark for the charter's memory and runtime gate.

    uv run python scripts/benchmark_scaling.py [output.json]

Workload A: a 2,000 x 200 count assemblage through diversity, Hellinger transform, PCA, Bray-Curtis
distance and average-linkage clustering. Workload B: exact-rational CONISS on a 500 x 100 table. Four further jobs exercise PGLS on 512 tips,
PAM on 2,000 x 200 counts, a 1,000-landmark TPS and a 16,384-sample Morlet CWT.
The seven specialist runs exercise PAST cases 6 and 14, sequence slotting,
Foster's wavelet transform and multivariate changepoint inference. Supply
the three checksummed datasets first (scripts/fetch_past.py).
The controller samples its own RSS plus the workload and every descendant in one ps snapshot about
every 10 ms. Each run must stay below the limit; the worker also reports its own OS high-water mark.
"""

import json
import os
import platform
import subprocess
import sys
import time

if __package__:
    from .fetch_past import ensure
else:
    from fetch_past import ensure

MATRIX_GUARD = """
pk.limits(matrix_bytes=1)
try:
    {expression}
except pk.PalaeoError as exc:
    if exc.code != "resource_limit":
        raise
else:
    raise ValueError("Tiny allocation budget did not fire")
"""

WORKLOADS = {
    "assemblage_2000x200": """
import json, resource, sys, time, warnings
import numpy as np
warnings.simplefilter("ignore")
rng = np.random.default_rng(20261205)
mean = rng.gamma(0.4, 12.0, size=200)
x = rng.poisson(mean * rng.lognormal(0.0, 0.6, size=(2000, 1)))
x[:, 0] += 1
timings = {}
def timed(name, call):
    start = time.perf_counter(); out = call(); timings[name] = time.perf_counter() - start; return out
start = time.perf_counter()
import palaeokit as pk
timings["import"] = time.perf_counter() - start
c = timed("counts", lambda: pk.counts(x))
timed("richness_shannon_simpson", lambda: (pk.richness(c), pk.shannon(c), pk.simpson(c)))
h = timed("hellinger", lambda: pk.hellinger(c))
timed("pca", lambda: pk.pca(h, matrix="covariance"))
d = timed("bray_curtis", lambda: pk.distance(c, "bray_curtis"))
timed("hclust_average", lambda: pk.hclust(d, method="average"))
timings["total"] = time.perf_counter() - start
""" + MATRIX_GUARD.format(expression='pk.distance(c, "bray_curtis")') + """
print(json.dumps({"timings_s": timings, "ru_maxrss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  "budget": "matrix_bytes=1", "guard": "resource_limit",
                  "modules": sorted(m for m in ("matplotlib", "pandas", "pydantic", "mcp") if m in sys.modules)}))
""",
    "coniss_500x100": """
import json, resource, time, warnings
import numpy as np
warnings.simplefilter("ignore")
rng = np.random.default_rng(20261205)
x = rng.poisson(rng.gamma(0.5, 20.0, size=100), size=(500, 100))
x[:, 0] += 1
start = time.perf_counter()
import palaeokit as pk
c = pk.counts(x, positions=np.arange(500.0))
z = pk.coniss(c, transform="hellinger")
total = time.perf_counter() - start
""" + MATRIX_GUARD.format(expression='pk.coniss(c, transform="hellinger")') + """
print(json.dumps({"timings_s": {"total": total}, "ru_maxrss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  "budget": "matrix_bytes=1", "guard": "resource_limit",
                  "zones": int(z.selected_zones)}))
""",
}


def analysis_workload(setup, expression, summary, *, budget="matrix_bytes=1_000_000", check="True"):
    return f"""
import json, resource, time, warnings
import numpy as np
import palaeokit as pk
warnings.simplefilter("ignore")
rng = np.random.default_rng(20261206)
start = time.perf_counter()
{setup}
def analyse():
    return {expression}
result = analyse()
quantity = float({summary})
if not np.isfinite(quantity) or not ({check}):
    raise ValueError("Invalid benchmark result")
pk.limits({budget})
try:
    analyse()
except pk.PalaeoError as exc:
    if exc.code != "resource_limit":
        raise
else:
    raise ValueError("The imposed allocation limit did not fire")
print(json.dumps({{"timings_s": {{"total": time.perf_counter()-start}}, "check_value": quantity, "budget": {budget!r},
                  "guard": "resource_limit", "ru_maxrss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}}))
"""


WORKLOADS.update({
    "pgls_512_tips": analysis_workload("""
labels = [f"t{i:03}" for i in range(512)]
level = list(labels)
while len(level)>1:
    level = [f"({a}:1,{b}:1)" for a,b in zip(level[::2],level[1::2])]
tree = pk.read_newick(("[&R]" + level[0] + ";").encode())
x = rng.normal(size=512)
data = pk.measurements({"x":x,"y":x+rng.normal(size=512)},samples=labels)
""", 'pk.pgls(tree,data,lambda_="ml")', "result.slope"),
    "kmedoids_2000x200_k5": analysis_workload("""
sz = rng.gamma(.4, 12., size=200) * rng.lognormal(0., .6, size=(2000, 1))
counts = rng.poisson(sz)
counts[:, 0] += 1
x = pk.counts(counts)
""", 'pk.kmedoids(x, 5, metric="bray_curtis")', "result.objective"),
    "tps_1000_grid40": analysis_workload("""
x = rng.uniform(-1,1,size=(1000,2))
y = x + .1*np.column_stack((x[:,0]*x[:,1],x[:,0]**2))
""", "pk.tps(x,y,grid_size=40)", "result.bending_energy"),
    "cwt_16384": analysis_workload("""
x = np.sin(2*np.pi*np.arange(16384)/64)+.25*rng.normal(size=16384)
""", 'pk.time_frequency(x,method="cwt")', "result.power.max()"),
    "paradoxididae_exhaustive": analysis_workload("""
x = pk.read_characters("benchmarks/past/legacy-data/paradoxididae.nex", outgroup="Elrathia")
""", 'pk.parsimony(x, method="exhaustive", model="fitch")', "result.best_length",
        budget="exhaustive_taxa=3", check="quantity==42 and result.n_trees==1 and result.evaluated==135135"),
    "eutheria_tbr": analysis_workload("""
x = pk.read_characters("benchmarks/past/legacy-data/eutheria.nex", outgroup="Monotremata")
""", 'pk.parsimony(x, method="tbr", model="fitch", replicates=3, seed=7)', "result.best_length",
        budget="search_nodes=1", check="quantity==71 and not result.truncated"),
    "alveolinid_ua": analysis_workload("""
x = pk.read_sections("benchmarks/past/legacy-data/alveolinid.dat", direction="top_down")
""", "pk.unitary_associations(x)", "len(result.uas)", budget="cliques=1",
        check="quantity==7 and result.n_cycles==1 and result.n_contradictions==22"),
    "alveolinid_conop": analysis_workload("""
x = pk.read_sections("benchmarks/past/legacy-data/alveolinid.dat", direction="top_down")
""", "pk.conop(x, steps=50, trials=50, seed=17)", "result.best_penalty",
        budget="annealing_trials=1", check="0 <= quantity <= result.current_penalty and result.moves>0"),
    "slotting_500x500": analysis_workload("""
x, y = np.arange(0,1000,2), np.arange(1,1000,2)
""", "pk.sequence_slotting(x,y)", "result.cpl", budget="matrix_bytes=1",
        check="quantity==999 and np.isclose(result.delta,1/998)"),
    "wwz_2048x64x64": analysis_workload("""
t = np.cumsum(rng.uniform(.4,1.6,2048))
x = np.sin(2*np.pi*t/32)+.25*rng.normal(size=len(t))
f = np.arange(1,65)/1024
centers = np.linspace(t[0],t[-1],64)
""", "pk.wwz(x, t=t, frequencies=f, centers=centers)", "result.peak_z",
        budget="matrix_bytes=1", check="result.power.shape==(64,64) and abs(result.peak_frequency-1/32)<.003"),
    "rjmcmc_150x3": analysis_workload("""
levels = np.array([[0,1,1],[3,1,4],[3,6,-1],[0,2,-1],[-3,2,.5]])
data = np.repeat(levels, [28,26,40,31,25], axis=0)+[.28,.4,.53]*rng.normal(size=(150,3))
x = pk.measurements(data, positions=np.cumsum(rng.uniform(.1,1,150)))
""", "pk.changepoints(x, max_changes=8, min_length=3, steps=2000, burn=500, chains=4, seed=86)",
        "result.mean_k", budget="mcmc_steps=1",
        check="np.isclose(result.change_probability.sum(),quantity) and result.expected.shape==(150,3)"),
})


def tree_rss_kib(controller, worker):
    """A simultaneous snapshot of the controller, worker, and the worker's descendants (excluding ps)."""
    snapshot = subprocess.run(["ps", "-axo", "pid=,ppid=,rss="], check=True, capture_output=True, text=True)
    rows = [tuple(map(int, line.split())) for line in snapshot.stdout.splitlines() if line.strip()]
    rss = {pid: size for pid, _, size in rows}
    if rss.get(controller, 0) <= 0:
        raise RuntimeError("ps did not provide the benchmark controller's RSS")
    if rss.get(worker, 0) <= 0:
        return None  # The worker may have exited between poll() and ps.
    children = {}
    for pid, ppid, _ in rows:
        children.setdefault(ppid, []).append(pid)
    pending = [worker]
    total = count = 0
    while pending:
        pid = pending.pop()
        total += rss[pid]
        count += 1
        pending.extend(children.get(pid, ()))
    return rss[controller] + total, total, count + 1


def run(name, code):
    start = time.perf_counter()
    peak = worker_peak = most = samples = 0
    with subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as process:
        try:
            while process.poll() is None:
                data = tree_rss_kib(os.getpid(), process.pid)
                if data is None:
                    if process.poll() is None:
                        raise RuntimeError(f"ps did not provide the running {name} worker's RSS")
                    break
                tree, workers, count = data
                peak, worker_peak, most = max(peak, tree), max(worker_peak, workers), max(most, count)
                samples += 1
                time.sleep(0.01)
        finally:
            if process.poll() is None:
                process.terminate()
        out, err = process.communicate()
    if process.returncode:
        raise RuntimeError(f"{name} failed: {err}")
    if not samples:
        raise RuntimeError(f"No live RSS samples for {name}")
    child = json.loads(out)
    divisor = 1024 if platform.system() == "Linux" else 1024**2
    return {"wall_s": round(time.perf_counter() - start, 3), "peak_tree_rss_mib": peak / 1024,
            "peak_worker_tree_rss_mib": worker_peak / 1024, "processes_in_tree": most, "rss_samples": samples,
            "child_ru_maxrss_mib": child.pop("ru_maxrss") / divisor, **child}


def main():
    start = time.perf_counter()
    results = {"host": {"platform": platform.platform(), "machine": platform.machine(), "cpus": os.cpu_count(),
                        "python": platform.python_version()},
               "method": "summed RSS of benchmark controller + workload + descendants in each ps snapshot, 10 ms between samples",
               "target_peak_tree_rss_mib": 500}
    try:
        problems = ensure(["paradoxididae.nex", "eutheria.nex", "alveolinid.dat"], check_only=True)
        if problems:
            raise RuntimeError(", ".join(problems) + ". Run scripts/fetch_past.py first.")
        for name, code in WORKLOADS.items():
            runs = [run(name, code) for _ in range(3)]
            best = min(runs, key=lambda item: item["wall_s"])
            results[name] = {**best, "wall_s_all_runs": [r["wall_s"] for r in runs],
                             "peak_tree_rss_mib_max_of_runs": max(r["peak_tree_rss_mib"] for r in runs),
                             "child_ru_maxrss_mib_max_of_runs": max(r["child_ru_maxrss_mib"] for r in runs),
                             "runs": runs}
        results["gate_passed"] = all(max(r["peak_tree_rss_mib"], r["child_ru_maxrss_mib"]) < 500
                                     and r["guard"] == "resource_limit"
                                     for name in WORKLOADS for r in results[name]["runs"])
    except (OSError, subprocess.CalledProcessError, RuntimeError, ValueError) as error:
        results.update(gate_passed=False, error=str(error))
    results["wall_s"] = round(time.perf_counter() - start, 3)
    text = json.dumps(results, indent=1)
    print(text)
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w", encoding="utf-8") as handle:
            handle.write(text + "\n")
    return 0 if results["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
