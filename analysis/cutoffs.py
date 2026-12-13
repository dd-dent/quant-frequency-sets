"""Re-carve every final checkpoint at 2 / 5 / 10 % and tally key frequency.
python cutoffs.py OUTDIR"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))   # common.py
import sys, json, re, torch, collections
from pathlib import Path
from statistics import mean
from common import *

out = Path(sys.argv[1]); R = {}
for f in sorted(out.glob("*/cells/*/final.pt")):
    if f.parts[-4][0] not in "ab": continue   # main run only: keyed by (grid, seed), other machines (c, d, e, g) would collide
    m = re.fullmatch(r"(.+)_s(\d+)_sp(\d+)", f.parent.name); g, s = m[1], int(m[2])
    net = Net(); net.load_state_dict(torch.load(f)); p = dict(net.named_parameters())
    if g != "fp32":
        p = {n: (from_blocks(n, QF[g](to_blocks(n, w.detach())[0]), to_blocks(n, w)[1]) if n in PERM else w) for n, w in p.items()}
    lo = logits(net, p)
    R[(g, s)] = {c: carve(lo, c) for c in (0.02, 0.05, 0.10)}
J = lambda a, b: len(set(a) & set(b)) / len(set(a) | set(b))
rows = {}
for c in (0.02, 0.05, 0.10):
    for g in sorted({g for g, _ in R}):
        js = [J(R[(g, s)][c]["keys"], R[("fp32", s)][c]["keys"]) for (gg, s) in R if gg == g and ("fp32", s) in R
              and R[(g, s)][c]["acc"] >= .95 and R[("fp32", s)][c]["acc"] >= .95]
        if js: rows.setdefault(g, {})[c] = (round(mean(js), 2), sum(j == 1 for j in js), len(js))
print("grid: cutoff -> (mean Jaccard to same-box fp32, exact, n)")
for g, v in rows.items(): print(f"{g:10s}", v)
cnt = collections.Counter(k for (g, s), v in R.items() if v[0.05]["acc"] >= .95 for k in v[0.05]["keys"])
nl = sum(v[0.05]["acc"] >= .95 for v in R.values())
sz = mean(len(v[0.05]["keys"]) for v in R.values() if v[0.05]["acc"] >= .95)
print(f"key counts over {nl} learned nets (mean set size {sz:.1f}, chance per key ~{nl * sz / 48:.1f}):", cnt.most_common(10))
fp = collections.Counter(k for (g, s), v in R.items() if g == "fp32" for k in v[0.05]["keys"])
print("fp32 nets only (one per seed and box):", fp.most_common(8))
json.dump({f"{g}_s{s}": {str(c): v[c]["keys"] for c in v} for (g, s), v in R.items()}, open(out / "cutoffs.json", "w"), indent=0)
