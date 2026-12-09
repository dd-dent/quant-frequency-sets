"""Rebuild the README tables from receipts/sets.json.  python table.py"""
import itertools, json

nets = json.load(open("receipts/sets.json"))["networks"]
by = {(n["grid"], n["seed"]): n for n in nets}


def jac(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b)


print(f"{'format':10} learned  overlap_fp32  overlap_trit")
for g in ["int8", "mxfp4", "int4", "trit_amax", "bin", "trit", "int8_mean"]:
    rows = [by[(g, s)] for s in range(4)]
    learned = sum(r["all_pairs_acc"] >= 0.95 for r in rows)
    jf = sum(jac(r["keys"], by[("fp32", s)]["keys"]) for s, r in enumerate(rows)) / 4
    jt = sum(jac(r["keys"], by[("trit", s)]["keys"]) for s, r in enumerate(rows)) / 4
    jt_s = "  -" if g == "trit" else f"{jt:.2f}"
    print(f"{g:10} {learned}/4      {jf:.2f}          {jt_s}")
base = [jac(by[("fp32", a)]["keys"], by[("fp32", b)]["keys"]) for a, b in itertools.combinations(range(4), 2)]
print(f"baseline: float32 vs float32, different seed and split, mean of 6 pairs: {sum(base) / len(base):.2f}")
