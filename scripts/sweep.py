"""Sweep MMVQ->MMQ cutoffs per weight type. Needs a llama.cpp build with the env-override hook (see README).
Usage: python -I sweep.py <llama-batched-bench> <model.gguf> default q4_K=5 q4_K=5+q6_K=7 ...
Prints per-step decode time (ms) for batch sizes 1..9, best of 2 runs."""
import os, subprocess, sys

exe, model, configs = sys.argv[1], sys.argv[2], sys.argv[3:]
NPL = [1, 2, 3, 4, 5, 6, 7, 8, 9]
NTG = 128

def run(env):
    out = subprocess.run([exe, "-m", model, "-ngl", "99", "-c", "4096", "-npp", "32", "-ntg", str(NTG),
                          "-npl", ",".join(map(str, NPL))], env=env, capture_output=True, text=True).stdout
    res = {}
    for line in out.splitlines():
        c = [x.strip() for x in line.split("|")]
        if len(c) > 8 and c[3].isdigit():
            res[int(c[3])] = float(c[7]) * 1000 / NTG  # T_TG seconds -> ms per step
    return res

print(f"{'config':>14} | " + " ".join(f"B={b:<5}" for b in NPL))
for cfg in configs:  # e.g. "default" or "q4_0=5+q6_K=8"
    env = dict(os.environ)
    if cfg != "default":
        env.update({f"PASCAL_MMVQ_{k}": v for k, v in (kv.split("=") for kv in cfg.split("+"))})
    a, b = run(env), run(env)
    best = {n: min(a[n], b[n]) for n in NPL}
    print(f"{cfg:>14} | " + " ".join(f"{best[n]:7.2f}" for n in NPL), flush=True)
