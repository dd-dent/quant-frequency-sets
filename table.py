"""Rebuild the README and ARTICLE tables from receipts/.  python table.py"""
import itertools, json
from statistics import mean

nets = json.load(open("receipts/more_n.json"))["networks"]
LEARNED = 0.95                       # all-pairs accuracy at or above this counts as learned


def jac(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b)


def net(grid, seed, job=None, steps=None):
    job = job or (f"a{seed}" if seed < 8 else f"b{seed}")
    return next(n for n in nets if n["grid"] == grid and n["seed"] == seed and n["box"]["job"] == job
                and (steps is None or n["steps"] == steps))


def row(grid, seeds, twin_job=None, twin_steps=None):
    """Overlap with the float32 twin from the same job (or from twin_job), over learned pairs."""
    rs = [(net(grid, s), net("fp32", s, twin_job(s) if twin_job else None, twin_steps)) for s in seeds]
    ok = [(q, t) for q, t in rs if q["all_pairs_acc"] >= LEARNED and t["all_pairs_acc"] >= LEARNED]
    j = [jac(q["keys"], t["keys"]) for q, t in ok]
    return len(ok), len(rs), mean(j), sum(x == 1 for x in j)


n4 = {(n["grid"], n["seed"]): n for n in json.load(open("receipts/sets_n4.json"))["networks"]}
print("First run: seeds 0-3, 12,000 steps (receipts/sets_n4.json)")
for g in ["int8", "trit"]:
    j = [jac(n4[(g, s)]["keys"], n4[("fp32", s)]["keys"]) for s in range(4)]
    print(f"  {g:5}  overlap with float32 {mean(j):.2f}  identical {sum(x == 1 for x in j)}/4")
b4 = [jac(n4[("fp32", a)]["keys"], n4[("fp32", b)]["keys"]) for a, b in itertools.combinations(range(4), 2)]
print(f"  baseline float32 vs float32, different seed and split: {mean(b4):.2f}")

print("Headline: seeds 0-15, 12,000 steps, twin = float32 network from the same job")
for g in ["int8", "trit"]:
    n, of, j, ex = row(g, range(16))
    print(f"  {g:5}  learned {n}/{of}  overlap {j:.2f}  exact twin set {ex}/{of}")

print("Format ladder: seeds 0-7 (AMD jobs a0-a7), 12,000 steps")
for g in ["int8", "int4", "mxfp4", "trit_amax", "bin", "trit"]:
    n, of, j, ex = row(g, range(8))
    print(f"  {g:10} learned {n}/{of}  overlap {j:.2f}  exact {ex}/{of}")
n, of, j, ex = row("int8_mean", range(8), twin_job=lambda s: "c0", twin_steps=36000)
_, _, j12, _ = row("int8_mean", range(8))
print(f"  {'int8_mean':10} learned {n}/{of}  overlap {j:.2f} vs 36k twins (job c0), {j12:.2f} vs 12k twins  [36,000 steps]")
im = [(net("int8_mean", s), net("trit", s)) for s in range(8)]
print(f"  int8_mean vs ternary, learned: {mean(jac(a['keys'], b['keys']) for a, b in im if a['all_pairs_acc'] >= LEARNED):.2f}")

same = sum(net("fp32", s)["keys"] == net("fp32", s, "c0", 36000)["keys"] for s in range(8))
print(f"Step control: 36k float32 twins with the same set as the 12k twins: {same}/8")

fp = [net("fp32", s) for s in range(16)]
base = [jac(a["keys"], b["keys"]) for a, b in itertools.combinations(fp, 2)]
print(f"Baseline: float32 vs float32, different seed and split, mean of {len(base)} pairs: {mean(base):.2f}")

main = [n for n in nets if n["box"]["job"][0] in "ab" and n["all_pairs_acc"] >= LEARNED]
for k in (45, 46):
    print(f"Frequency {k}: in {sum(k in n['keys'] for n in main)} of {len(main)} learned sets "
          f"(float32 alone: {sum(k in n['keys'] for n in fp)} of 16)")

print("Run length (addendum A2): int8 and clipped int8 run long, each vs a float32 twin at the same step")
long = [(net("int8", s, "d0"), net("fp32", s, "c0", 32000)) for s in range(8)] + \
       [(net("int8", s, f"e{s - s % 2}"), net("fp32", s, f"e{s - s % 2}")) for s in range(8, 16)]
clip = [(net("int8_mean", s), net("fp32", s, "c0", 36000)) for s in range(8)] + \
       [(net("int8_mean", s, f"e{s - s % 2}"), net("fp32", s, f"e{s - s % 2}")) for s in range(8, 16)]
for name, ps in [("int8 (seeds 0-7 at 32k*, 8-15 at 36k)", long), ("int8_mean (36k)", clip)]:
    ok = [jac(q["keys"], t["keys"]) for q, t in ps if q["all_pairs_acc"] >= LEARNED and t["all_pairs_acc"] >= LEARNED]
    print(f"  {name:38} learned pairs {len(ok)}/16  overlap {mean(ok):.2f}  exact {sum(j == 1 for j in ok)}/16")
print("  * the seeds 0-7 job hit its 5 h timeout at 32-33k steps; read at its step-32,000 checkpoint vs the twin's")

ctl = json.load(open("receipts/controls.json"))["networks"]
print("Controls (addendum A3): each arm vs the float32 twin from the same job, 12,000 steps, AMD machines")
for arm, seeds in [("reinit", range(16)), ("noise_int8", range(8)), ("noise_trit", range(8))]:
    pairs = []
    for s in seeds:
        tw = next(n for n in ctl if n["arm"] == "twin" and n["split"] == s)
        q = next(n for n in ctl if n["arm"] == arm and n["split"] == s)
        if tw["all_pairs_acc"] >= LEARNED and q["all_pairs_acc"] >= LEARNED:
            pairs.append(jac(q["keys"], tw["keys"]))
    print(f"  {arm:10} learned pairs {len(pairs)}/{len(seeds)}  overlap {mean(pairs):.2f}  exact {sum(j == 1 for j in pairs)}/{len(seeds)}")
same = sum(next(n for n in ctl if n["arm"] == "twin" and n["split"] == s)["keys"] == net("fp32", s)["keys"] for s in range(8))
print(f"  control twins with the same set as the main run's twins (seeds 0-7, same processor): {same}/8")

# Ternary vs re-init, seed by seed, both read against the same twin (the AMD control twin), and a two-sided sign test
from math import comb
def sign_p(w, l):
    n, k = w + l, min(w, l)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
tw = {s: next(n for n in ctl if n["arm"] == "twin" and n["split"] == s) for s in range(16)}
ri = {s: next(n for n in ctl if n["arm"] == "reinit" and n["split"] == s) for s in range(16)}
jt = [jac(net("trit", s)["keys"], tw[s]["keys"]) for s in range(16)]
jr = [jac(ri[s]["keys"], tw[s]["keys"]) for s in range(16)]
w, l = sum(a > b for a, b in zip(jt, jr)), sum(a < b for a, b in zip(jt, jr))
print(f"Ternary vs re-init, same twin per seed: ternary higher in {w}, lower in {l}, tied {16 - w - l}; sign test p = {sign_p(w, l):.3f}")
print(f"  ternary exact against that twin: {sum(j == 1 for j in jt)}/16 (seed 15 matches the AMD twin exactly; its own Intel twin differs)")
nt = [jac(next(n for n in ctl if n["arm"] == "noise_trit" and n["split"] == s)["keys"], tw[s]["keys"]) for s in range(8)]
w, l = sum(a > b for a, b in zip(nt, jt[:8])), sum(a < b for a, b in zip(nt, jt[:8]))
print(f"Ternary-sized noise vs ternary, seeds 0-7: noise higher in {w}, lower in {l}; sign test p = {sign_p(w, l):.3f}")
