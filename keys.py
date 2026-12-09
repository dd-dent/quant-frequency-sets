"""Print each trained network's final frequency set, and the overlap of every pair.
python keys.py cells/fp32_s0_sp0 cells/int8_s0_sp0 cells/trit_s0_sp0"""
import itertools, json, sys

sets = {}
for d in sys.argv[1:]:
    last = json.load(open(f"{d}/log.json"))[-1]
    sets[d] = set(last["keys"])
    flag = "" if last["allpairs"] >= 0.95 else "   (below .95: not learned, set not comparable)"
    print(f"{d}: frequencies {sorted(last['keys'])}  test acc {last['test_acc']:.3f}  all-pairs acc {last['allpairs']:.3f}{flag}")
for a, b in itertools.combinations(sets, 2):
    print(f"overlap {a} vs {b}: {len(sets[a] & sets[b]) / len(sets[a] | sets[b]):.2f}")
