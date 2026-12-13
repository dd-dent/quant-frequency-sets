"""Draw every figure from receipts/ alone.  python analysis/figures.py [FIGDIR]   (run from the repo root; FIGDIR defaults to figs/)
Writes fig0-fig4 PNGs and figures_data.json (the numbers each figure plots)."""
import json, sys
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "figs"); fig_dir.mkdir(parents=True, exist_ok=True)
NETS = json.load(open("receipts/more_n.json"))["networks"]
CTL = json.load(open("receipts/controls.json"))["networks"]
LOGS = json.load(open("receipts/logs.json"))["logs"]
LEARNED = 0.95

BLUE, ORANGE, GREY, AQUA, VIOLET = "#257de0", "#f47230", "#8a8a8a", "#00a38a", "#6a4ce2"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
J = lambda a, b: len(set(a) & set(b)) / len(set(a) | set(b))


def net(grid, seed, job=None, steps=None):
    job = job or (f"a{seed}" if seed < 8 else f"b{seed}")
    c = [n for n in NETS if n["grid"] == grid and n["seed"] == seed and n["box"]["job"] == job and (steps is None or n["steps"] == steps)]
    return c[0] if c else None


def ctl(arm, split):
    return next(n for n in CTL if n["arm"] == arm and n["split"] == split)


def ok(*ns): return all(n is not None and n["all_pairs_acc"] >= LEARNED for n in ns)


def caption(fig, text, y=.012):
    fig.text(.01, y, text, color=INK2, fontsize=8.2, ha="left", va="bottom", wrap=True)


data = {}

# F0: what a frequency set is. Seed 0, amplitude at every frequency, float32 / int8 / ternary.
fig, axs = plt.subplots(3, 1, figsize=(7.2, 5.0), dpi=200, sharex=True)
f0 = {}
for ax, (g, lab, col) in zip(axs, [("fp32", "float32", INK), ("int8", "int8", BLUE), ("trit", "ternary", ORANGE)]):
    n = net(g, 0); amp = n["amp_all"]; f0[g] = dict(amp=amp, keys=n["keys"])
    ks = range(1, 49)
    ax.vlines(ks, 0, amp, color=[col if k in n["keys"] else "#cfcfcf" for k in ks], lw=2.4)
    ax.axhline(.05, color=INK2, lw=.9, ls=(0, (3, 2)))
    for k in n["keys"]:
        ax.text(k, amp[k - 1] + .06, str(k), ha="center", va="bottom", fontsize=8, color=col, fontweight="bold")
    ax.set_ylim(0, 1.32); ax.set_yticks([0, .5, 1]); ax.set_ylabel(lab, rotation=0, ha="right", va="center", color=col, fontsize=10)
    ax.text(48.6, .07, "5 % cut", fontsize=7, color=INK2, ha="right", va="bottom")
axs[-1].set_xticks([1, 6, 12, 18, 24, 30, 36, 42, 48]); axs[-1].set_xlabel("Fourier frequency k")
data["f0"] = f0
fig.suptitle("Same start, same data: int8 picks float32's frequencies {1, 10, 45}; ternary picks {6, 10, 25}",
             x=.01, ha="left", fontsize=10.5, color=INK)
fig.text(.01, .895, "Seed 0. The task is clock arithmetic: (a + b) mod 97. The network places numbers on circles that turn at a few speeds,\n"
                    "its Fourier frequencies k; those few speeds are its frequency set.", fontsize=8.2, color=INK2, ha="left")
caption(fig, "Each bar is how strongly the network uses one frequency, relative to its strongest. Bars drawn in black, blue or orange\n"
             "reach the dashed 5 % line and make up the set; every other frequency is near zero.")
fig.tight_layout(rect=(0, .08, 1, .87)); fig.savefig(fig_dir / "fig0_what_a_set_is.png"); plt.close(fig)

# F1: per-seed overlap with the float32 twin: int8, ternary, and a float32 re-init on the same split
f1 = {"int8": [], "trit": [], "reinit": []}
for s in range(16):
    tw = net("fp32", s)
    for g in ("int8", "trit"):
        q = net(g, s); f1[g].append(J(q["keys"], tw["keys"]) if ok(q, tw) else None)
    t2, ri = ctl("twin", s), ctl("reinit", s); f1["reinit"].append(J(ri["keys"], t2["keys"]) if ok(t2, ri) else None)
data["f1"] = f1
fig, ax = plt.subplots(figsize=(7.2, 3.3), dpi=200)
for g, col, mk, lab, dx, z in [("int8", BLUE, "o", "int8", -.24, 3), ("reinit", GREY, "s", "float32, other init", .24, 3), ("trit", ORANGE, "D", "ternary", 0, 4)]:
    ys = f1[g]; xs = [s + dx for s in range(16) if ys[s] is not None]; ys2 = [y for y in ys if y is not None]
    ax.plot(xs, ys2, mk, ms=6, color=col, mec="white", mew=1.0, label=lab, zorder=z)
    m = mean(ys2); ax.axhline(m, color=col, lw=1.4, ls=(0, (4, 3)), zorder=2)
    ax.text(15.7, m, f"{lab}  {m:.2f}", va="center", ha="left", color=INK, fontsize=8.5)
ax.set_xticks(range(16)); ax.set_xlim(-0.6, 15.5); ax.set_ylim(-0.05, 1.1)
ax.set_xlabel("seed (each seed is its own init and data split)"); ax.set_ylabel("overlap with the\nfloat32 twin")
ax.grid(axis="y", color=GRID, lw=.8); ax.set_axisbelow(True)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=8.5)
acc = min(n["all_pairs_acc"] for g in ("fp32", "int8", "trit") for n in (net(g, s) for s in range(16)))
fig.suptitle("16 seeds: int8 keeps float32's frequencies; ternary keeps little more than a fresh init would", x=.01, ha="left", fontsize=10.5, color=INK)
fig.text(.01, .895, f"Every network here learns the task: at least {acc:.1%} of all 9,409 sums right, ternary included.", fontsize=8.6, color=INK, ha="left")
caption(fig, "Each mark is one seed. Its twin is a float32 network trained from the same init on the same data; 1 = exactly the twin's\n"
             "frequencies, 0 = none shared. Grey squares: a float32 network from a different init on the same data. Dashed lines are means.")
fig.tight_layout(rect=(0, .1, 1, .9)); fig.subplots_adjust(right=.78); fig.savefig(fig_dir / "fig1_int8_vs_trit_n16.png"); plt.close(fig)

# F2: the sets themselves, seeds 0-15
fig, ax = plt.subplots(figsize=(7.2, 5.3), dpi=200)
off = {"fp32": 0, "int8": 0, "trit": -.3}; sty = {"fp32": (INK, "s"), "int8": (BLUE, "o"), "trit": (ORANGE, "D")}
f2 = {}
for s in range(16):
    for g in ["fp32", "int8", "trit"]:
        ks = net(g, s)["keys"]; f2[f"{g}_s{s}"] = ks; col, mk = sty[g]
        if g == "int8":   # hollow ring, drawn over float32's square, so a kept frequency shows both
            ax.plot(ks, [15 - s] * len(ks), "o", ms=8.5, mfc="none", mec=col, mew=1.6, zorder=4)
        else:
            ax.plot(ks, [15 - s + off[g]] * len(ks), mk, ms=4.2 if g == "fp32" else 4.6, color=col, mec="white", mew=.5, zorder=3)
data["f2"] = f2
for g, lab in [("fp32", "float32"), ("int8", "int8"), ("trit", "ternary")]:
    col, mk = sty[g]
    if g == "int8": ax.plot([], [], "o", ms=8, mfc="none", mec=col, mew=1.6, label=lab)
    else: ax.plot([], [], mk, color=col, ms=6, label=lab)
ax.set_yticks(range(16)); ax.set_yticklabels([f"seed {s}" for s in range(15, -1, -1)], fontsize=8)
ax.set_xticks([1, 6, 12, 18, 24, 30, 36, 42, 48]); ax.set_xlim(0, 49.5); ax.set_xlabel("Fourier frequency k")
ax.grid(axis="y", color="#f2f2f2", lw=.8); ax.set_axisbelow(True)
ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, 1.07), frameon=False, fontsize=9)
ax.set_title("Seed by seed: int8's rings mostly circle float32's squares; ternary's diamonds mostly don't", loc="left", fontsize=10, color=INK, pad=22)
caption(fig, "One row per seed, one mark per frequency in that network's set. A blue ring around a black square: int8 kept float32's\n"
             "frequency. A ring with no square, or a square with no ring: they differ. Orange diamonds, just below, are ternary's set.")
fig.tight_layout(rect=(0, .07, 1, 1)); fig.savefig(fig_dir / "fig2_sets_by_seed.png"); plt.close(fig)

# F3: every format and control, seeds 0-7, mean + per-seed dots
def pairs(q_of, tw_of, seeds=range(8)):
    v = []
    for s in seeds:
        q, t = q_of(s), tw_of(s)
        if ok(q, t): v.append(J(q["keys"], t["keys"]))
    return v


rows = [("int8", "int8", "255 levels", lambda s: net("int8", s), lambda s: net("fp32", s), BLUE, False),
        ("int8_long", "int8, 32k steps", "255", lambda s: net("int8", s, "d0"), lambda s: net("fp32", s, "c0", 32000), BLUE, False),
        ("noise_int8", "float32 + int8-sized noise", "control", lambda s: ctl("noise_int8", s), lambda s: ctl("twin", s), GREY, False),
        ("int4", "int4", "15", lambda s: net("int4", s), lambda s: net("fp32", s), BLUE, False),
        ("mxfp4", "MX-FP4", "15, top can clip", lambda s: net("mxfp4", s), lambda s: net("fp32", s), BLUE, False),
        ("noise_trit", "float32 + ternary-sized noise", "control", lambda s: ctl("noise_trit", s), lambda s: ctl("twin", s), GREY, False),
        ("int8_mean", "int8 clipped, 36k steps", "255, clipped", lambda s: net("int8_mean", s), lambda s: net("fp32", s, "c0", 36000), BLUE, True),
        ("trit_amax", "ternary, absmax", "3", lambda s: net("trit_amax", s), lambda s: net("fp32", s), BLUE, False),
        ("bin", "1-bit", "2", lambda s: net("bin", s), lambda s: net("fp32", s), BLUE, False),
        ("trit", "ternary, mean|w|", "3, clipped", lambda s: net("trit", s), lambda s: net("fp32", s), BLUE, True),
        ("reinit", "float32, other init", "control", lambda s: ctl("reinit", s), lambda s: ctl("twin", s), GREY, False)]
rows = [r for r in rows if r[3](0) is not None]
f3 = {r[0]: pairs(r[3], r[4]) for r in rows}
data["f3"] = f3
fig, ax = plt.subplots(figsize=(7.2, 0.34 * len(rows) + 2.3), dpi=200)
for i, (key, name, lev, _, _, col, clipped) in enumerate(rows):
    y = len(rows) - 1 - i; vals = f3[key]; m = mean(vals)
    ax.barh(y, m, height=.56, color=col if not clipped else "white", edgecolor=col, lw=1.5, hatch="////" if clipped else None, zorder=2)
    ax.plot(vals, [y] * len(vals), "o", ms=4.5, color="white", mec=INK, mew=.9, zorder=3)
    ax.text(1.07, y, f"{m:.2f}", va="center", color=INK, fontsize=9)
    ax.text(-0.02, y, f"{name}  ({lev})", va="center", ha="right", color=INK if col != GREY else INK2, fontsize=8.6)
ax.set_yticks([]); ax.set_xlim(0, 1.04); ax.spines["left"].set_visible(False)
ax.text(1.07, len(rows) - .35, "mean", va="bottom", color=INK2, fontsize=8)
ax.set_xlabel("overlap with the float32 twin")
ax.grid(axis="x", color=GRID, lw=.8); ax.set_axisbelow(True)
fig.suptitle("Every format and control, seeds 0-7: what's kept of float32's frequency set", x=.01, ha="left", fontsize=10.5, color=INK)
caption(fig, "Bars are means over seeds whose networks learned; dots are single seeds, and a dot at 1 is a seed that kept exactly the\n"
             "twin's set. Weights are quantized in blocks of 32 that share one scale. absmax: the scale comes from the block's largest\n"
             "weight, so nothing clips. mean|w| (hatched): the scale comes from the block's mean weight size, so larger weights clip.\n"
             "Grey bars are float32 with no quantization: random noise of int8's or ternary's error size, to test whether error size alone\n"
             "explains a format, and a different init, as a floor. Seeds 0-7 only, the seeds whose machines ran every format.\n"
             "Long runs are compared with twins at the same step.")
fig.tight_layout(rect=(0, .2, 1, .96)); fig.subplots_adjust(left=.4, right=.92); fig.savefig(fig_dir / "fig3_format_ladder.png"); plt.close(fig)

# F4: how a set appears during training, seed 2
fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.4), dpi=200, sharey=True, sharex=True)
for ax, (key, lab, col) in zip(axs, [("a2/fp32_s2_sp2", "float32", INK), ("a2/trit_s2_sp2", "ternary", ORANGE),
                                     ("a2/int8_mean_s2_sp2", "int8 clipped", BLUE)]):
    L = LOGS[key]
    for step, ap, te, ks in L:
        if step == 0: continue
        ax.plot([step / 1000] * len(ks), ks, "_" if len(ks) > 12 else "o", ms=3 if len(ks) <= 12 else 4, color=col, alpha=.85 if ap >= LEARNED else .3)
    lr = next((st for st, ap, _, _ in L if ap >= LEARNED), None)
    if lr: ax.axvline(lr / 1000, color=INK2, lw=1, ls=(0, (2, 2))); ax.text(lr / 1000, 50.5, "learned", fontsize=7, color=INK2, ha="center")
    ax.set_title(lab, fontsize=9, color=INK, loc="left"); ax.set_xlabel("step (thousands)", fontsize=8)
    ax.grid(axis="y", color="#f2f2f2"); ax.set_ylim(0, 52); ax.set_xlim(0, 37)
    if L[-1][0] < 30000: ax.text(L[-1][0] / 1000 + 1, 2, "run ends\nat 12k", fontsize=6.5, color=INK2)
axs[0].set_ylabel("frequencies in the set")
fig.suptitle("Seed 2 over training: clipped int8 lands on ternary's {4, 24, 37}", x=.01, ha="left", fontsize=10.5, color=INK)
caption(fig, "Each column of marks is the set read every 500 steps. Faint marks: before the network learned the task (under 95 % of\n"
             "all sums right). Solid marks: after. Early on many frequencies pass the 5 % cut; the set narrows as the network learns.")
fig.tight_layout(rect=(0, .1, 1, .97)); fig.savefig(fig_dir / "fig4_seed2_over_training.png"); plt.close(fig)

json.dump(data, open(fig_dir / "figures_data.json", "w"), indent=0)
print("ok", sorted(p.name for p in fig_dir.iterdir()))
