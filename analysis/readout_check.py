"""Does carve() manufacture frequencies 45/46?
(1) pure-noise logits; (2) 300 random planted 3-5 key sets + unit noise: exact recovery, extras;
(3) planted {45,46} vs {3,4} vs {23,24} recovery.  Seeded (rng 0)."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))   # common.py
import numpy as np, collections
from common import carve, P, S_, FREQS
rng = np.random.default_rng(0); c = np.arange(P)
cnt = collections.Counter(); sz = []
for _ in range(300):
    k = carve(rng.standard_normal((P * P, P)))["keys"]; cnt.update(k); sz.append(len(k))
print("noise: mean set size", np.mean(sz), "count of 45/46", cnt[45], cnt[46], "median per k", np.median([cnt[k] for k in FREQS]))
ok = 0; extra = collections.Counter(); miss = 0
for _ in range(300):
    ks = rng.choice(FREQS, rng.integers(3, 6), replace=False); lo = np.zeros((P * P, P))
    for k in ks: lo += rng.uniform(1, 3) * np.cos(2 * np.pi * k * (S_[:, None] - c) / P + rng.uniform(0, 2 * np.pi))
    lo += rng.standard_normal(lo.shape); got = set(carve(lo)["keys"]); ok += got == set(ks.tolist())
    extra.update(got - set(ks.tolist())); miss += len(set(ks.tolist()) - got)
print("planted: exact", ok, "/300  misses", miss, "extras", sum(extra.values()), "extras at 45/46", extra[45], extra[46])
for pair in [(45, 46), (3, 4), (23, 24)]:
    r = 0
    for _ in range(100):
        lo = np.zeros((P * P, P))
        for k in pair + (int(rng.integers(5, 40)),): lo += 2 * np.cos(2 * np.pi * k * (S_[:, None] - c) / P + rng.uniform(0, 6.3))
        lo += rng.standard_normal(lo.shape); r += set(pair) <= set(carve(lo)["keys"])
    print("planted", pair, "recovered", r, "/100")
