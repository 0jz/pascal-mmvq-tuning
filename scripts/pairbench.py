"""Paired base-vs-PR llama-batched-bench runs, alternating order.
Usage: BASE_BENCH=<base llama-batched-bench> PR_BENCH=<patched llama-batched-bench> [CUDA_BIN=<dir with CUDA DLLs>] python -I pairbench.py <out_dir> <model> [<model> ...]"""
import os, statistics, subprocess, sys

BUILDS = {"base": os.environ["BASE_BENCH"], "pr": os.environ["PR_BENCH"]}
NPL = "1,2,4,5,6,7,8,9,16"
ITERS = 3
out_dir, models = sys.argv[1], sys.argv[2:]
os.makedirs(out_dir, exist_ok=True)

def run(build, model):
    cmd = [BUILDS[build], "-m", model, "-ngl", "99", "-c", "8192", "-npp", "32", "-ntg", "128", "-npl", NPL]
    env = dict(os.environ)
    if os.environ.get("CUDA_BIN"):
        env["PATH"] = os.environ["CUDA_BIN"] + os.pathsep + env["PATH"]
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if p.returncode != 0:
        sys.exit(f"{build} failed ({p.returncode}): {p.stderr[-500:]}")
    out = p.stdout
    rows = {}
    for line in out.splitlines():
        c = [x.strip() for x in line.split("|")]
        if len(c) > 8 and c[3].isdigit():
            rows[int(c[3])] = float(c[8])  # S_TG t/s
    return out, rows

for model in models:
    name = os.path.basename(model).replace(".gguf", "")
    res = {"base": [], "pr": []}
    with open(f"{out_dir}/{name}.txt", "w") as f:
        for i in range(ITERS):
            for build in (["base", "pr"] if i % 2 == 0 else ["pr", "base"]):
                out, rows = run(build, model)
                res[build].append(rows)
                f.write(f"### {build} iteration {i + 1}\n{out}\n")
    print(f"\n{name}  (S_TG t/s, mean of {ITERS} paired runs)")
    print(f"{'npl':>4} {'base':>9} {'PR':>9} {'gain':>7}")
    for n in map(int, NPL.split(",")):
        b = statistics.mean(r[n] for r in res["base"])
        p = statistics.mean(r[n] for r in res["pr"])
        print(f"{n:>4} {b:9.1f} {p:9.1f} {100 * (p / b - 1):+6.1f}%", flush=True)
