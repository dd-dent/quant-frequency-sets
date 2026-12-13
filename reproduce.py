"""Train float32, int8 and ternary twins and print their frequency sets.

    uv run reproduce.py                     # seed 0: fp32, int8, trit (about 25 min, 3 cores)
    uv run reproduce.py --seeds 0 1 2 3     # the original 4-seed table
    uv run reproduce.py --seeds 0 --formats fp32 int8 int4 mxfp4 trit_amax bin trit

Every network runs on ONE math thread. That is set here, before torch loads, because
BLAS libraries pick their thread count from the CPU affinity mask, not from a container's
CPU quota, and a different thread count changes the low bits of every sum. Each seed's
init is loaded from inits/ so every machine starts from the same weights.

What to expect: bit-identical results hold within a CPU family (our Intel machines agreed
with each other, as did our AMD machines), but Intel and AMD diverge in the low bits from
step 2. So compare your int8 network with YOUR float32 network, not with our printed sets:
int8 should mostly match it, ternary mostly not.
"""
import os
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"
os.environ.setdefault("RO_INIT", "1")

import argparse, itertools, json, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--seeds", type=int, nargs="+", default=[0])
ap.add_argument("--formats", nargs="+", default=["fp32", "int8", "trit"],
                choices=["fp32", "int8", "int4", "mxfp4", "trit", "trit_amax", "bin", "int8_mean"])
ap.add_argument("--steps", type=int, default=12000)
ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1, help="networks trained at once (one core each)")
a = ap.parse_args()

cells = [(s, f) for s in a.seeds for f in a.formats]
cell = lambda s, f: ROOT / "cells" / f"{f}_s{s}_sp{s}"


def run(sf):
    s, f = sf
    if (cell(s, f) / "log.json").exists():
        return sf, 0
    print(f"start {f} seed {s}", flush=True)
    r = subprocess.run([sys.executable, "train.py", str(s), str(s), f, str(a.steps)], cwd=ROOT,
                       stdout=subprocess.DEVNULL)
    return sf, r.returncode


print(f"{len(cells)} networks, {min(a.jobs, len(cells))} at a time, {a.steps} steps each", flush=True)
with ThreadPoolExecutor(a.jobs) as ex:
    for (s, f), rc in ex.map(run, cells):
        print(f"done  {f} seed {s}" + ("" if rc == 0 else f"  FAILED (exit {rc})"), flush=True)

jac = lambda x, y: len(x & y) / len(x | y)
for s in a.seeds:
    print(f"\nseed {s}")
    last = {f: json.load(open(cell(s, f) / "log.json"))[-1] for f in a.formats if (cell(s, f) / "log.json").exists()}
    for f, r in last.items():
        flag = "" if r["allpairs"] >= 0.95 else "   (below .95 all-pairs: not learned yet)"
        print(f"  {f:9} frequencies {sorted(r['keys'])}  all-pairs acc {r['allpairs']:.3f}{flag}")
    if "fp32" in last:
        for f in last:
            if f != "fp32":
                print(f"  overlap {f} vs fp32: {jac(set(last[f]['keys']), set(last['fp32']['keys'])):.2f}")
