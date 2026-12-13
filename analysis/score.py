"""Score the main run.  python score.py OUTDIR [ORIG_SETS_JSON]
OUTDIR = the run's output dir, one subdir per machine (a0..a7, b8..b15).
Writes sets.json (the shape of receipts/more_n.json) and prints the preregistered readouts M1-M8 (receipts/PREREG.md) and the sink test."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))   # common.py
import json, sys, re, itertools
from pathlib import Path
from statistics import mean

out = Path(sys.argv[1]); orig = json.load(open(sys.argv[2]))["networks"] if len(sys.argv) > 2 else []
nets = []
for box in sorted(out.iterdir()):
    # Only the main run (machines a*, b*). Networks are keyed by (grid, seed), so any other machine (c0, d0, e*, g*: the
    # 36k twins, the run-length and control runs) would silently replace a main-run network.
    if not box.is_dir() or box.name[0] not in "ab": continue
    bt = (box / "box.txt").read_text() if (box / "box.txt").exists() else ""
    cpu = (re.search(r"model name\s*:\s*(.+)", bt) or [None, "?"])[1].strip()
    for c in sorted((box / "cells").glob("*")):
        m = re.fullmatch(r"(.+)_s(\d+)_sp(\d+)", c.name)
        lj = c / "log.json"
        if not m or not lj.exists(): continue
        last = json.load(open(lj))[-1]
        nets.append(dict(grid=m[1], seed=int(m[2]), split=int(m[3]), keys=last["keys"], all_pairs_acc=last["allpairs"],
                         test_acc=last["test_acc"], steps=last["step"], box=dict(job=box.name, cpu=cpu),
                         done=(c / "final.pt").exists()))
json.dump(dict(note="more-seeds run 2026-12-12, preregistration receipts/PREREG.md (versions and hashes: receipts/PREREG_VERSIONS.md); Jaccard against the same-machine fp32 twin",
               networks=nets), open(out / "sets.json", "w"), indent=1)

N = {(n["grid"], n["seed"]): n for n in nets}
L = lambda n: n["all_pairs_acc"] >= 0.95
J = lambda a, b: len(set(a) & set(b)) / len(set(a) | set(b))
def jac(g, ref, seeds):
    r = [(s, J(N[(g, s)]["keys"], N[(ref, s)]["keys"])) for s in seeds
         if (g, s) in N and (ref, s) in N and L(N[(g, s)]) and L(N[(ref, s)])]
    return r
print(f"{len(nets)} networks, {sum(n['done'] for n in nets)} finished")
for g in ["fp32", "int8", "trit", "mxfp4", "int4", "trit_amax", "bin", "int8_mean"]:
    rows = [N[(g, s)] for s in range(16) if (g, s) in N]
    if not rows: continue
    jf, jt = jac(g, "fp32", range(16)), jac(g, "trit", range(16))
    print(f"{g:10s} n={len(rows):2d} learned={sum(map(L, rows)):2d}  J(fp32)={mean(j for _, j in jf) if jf else float('nan'):.2f} "
          f"exact={sum(j == 1 for _, j in jf)}/{len(jf)}  J(trit)={mean(j for _, j in jt) if jt else float('nan'):.2f}")
S = range(4, 16)
r = {}
j8, jt = jac("int8", "fp32", S), jac("trit", "fp32", S)
r["M1"] = bool(j8) and mean(j for _, j in j8) >= .80
r["M2"] = bool(jt) and mean(j for _, j in jt) <= .40
r["M3"] = sum(j == 1 for _, j in jt) <= 2
r["M4"] = sum(L(N[("trit", s)]) for s in S if ("trit", s) in N) >= 11
im = [N[("int8_mean", s)] for s in range(8) if ("int8_mean", s) in N]
r["M5"] = sum(map(L, im)) >= 4
a, b = jac("int8_mean", "trit", range(8)), jac("int8_mean", "fp32", range(8))
r["M6"] = bool(a) and mean(j for _, j in a) > mean(j for _, j in b)
O = {(n["grid"], n["seed"]): n["keys"] for n in orig}
rep = [(g, s, sorted(N[(g, s)]["keys"]) == sorted(O[(g, s)])) for g in ["fp32", "int8", "trit"] for s in range(4)
       if (g, s) in N and (g, s) in O]
r["M7"] = sum(x for *_, x in rep) >= 10 if rep else None
lm = {g: mean(j for _, j in jac(g, "fp32", range(8)) or [(0, float("nan"))]) for g in ["int8", "int4", "mxfp4", "trit_amax", "bin", "trit"]}
r["M8"] = lm["int8"] > max(lm["int4"], lm["mxfp4"]) > max(lm["trit_amax"], lm["bin"], lm["trit"])
print("ladder means seeds 0-7:", {k: round(v, 2) for k, v in lm.items()})
print("seeds 0-3 replication:", [(g, s) for g, s, ok in rep if not ok] or "all match", f"{sum(x for *_, x in rep)}/{len(rep)}")
P = dict(M1=.85, M2=.75, M3=.80, M4=.85, M5=.45, M6=.60, M7=.55, M8=.50)
for k, v in r.items(): print(k, v, f"p={P[k]}")
br = [(P[k] - (1 if v else 0)) ** 2 for k, v in r.items() if v is not None]
print(f"Brier {mean(br):.3f} over {len(br)}")
e8 = jac("int8", "fp32", range(16)); et = jac("trit", "fp32", range(16))
r8, rt = sum(j == 1 for _, j in e8) / max(len(e8), 1), sum(j == 1 for _, j in et) / max(len(et), 1)
print(f"SINK test seeds 0-15 (new boxes): exact-keep int8 {r8:.2f} vs trit {rt:.2f} -> {'SUNK' if r8 - rt <= .25 else 'holds'}")
