# Training with quantized weights from step 0 changes which Fourier frequencies a tiny transformer learns

**Claim.** Train the same one-layer transformer on addition mod 97, from the same random init on the same data split, with different weight quantization during training. In float32 and in int8 it learns the same set of Fourier frequencies as each other. With ternary weights from step 0 it still reaches 100% test accuracy, but with a mostly different set. *Bound: one toy task, one architecture, 4 networks per format; why it happens is open (see "What we don't know").*

**Number.** Overlap with the float32 network's frequency set, same seed and split, mean over seeds 0 to 3 (Jaccard: shared frequencies ÷ all frequencies in either set):

| weights during training | overlap with float32 |
|---|---|
| int8 | **.94** (3 of 4 identical) |
| ternary: weights in {−1, 0, +1} × a per-block scale | **.20** (all 4 still learn the task) |
| *baseline: another float32 network, different seed and split* | *.08* |

*Bound: n = 4. Learned networks hold 3 to 6 frequencies, so a single frequency changes an overlap by up to .5. The baseline changes seed and split together. `python table.py` rebuilds these numbers from `receipts/sets.json`.*

**Command.** Three runs, one CPU thread each, about 25 minutes on a 4-vCPU machine:

```
pip install torch numpy        # use python3 below if that's your command
python train.py 0 0 fp32 &  python train.py 0 0 int8 &  python train.py 0 0 trit &  wait
python keys.py cells/fp32_s0_sp0 cells/int8_s0_sp0 cells/trit_s0_sp0
```

All 12 networks behind the headline (about 2 hours on 4 vCPUs: four rounds of three): `for s in 0 1 2 3; do for f in fp32 int8 trit; do python train.py $s $s $f & done; wait; done`

We got exactly this on 2026-12-09 (torch 2.15.0 CPU from PyPI, numpy 2.5.3, Python 3.13, x86 with AVX-512):

```
cells/fp32_s0_sp0: frequencies [1, 10, 45]  test acc 1.000  all-pairs acc 1.000
cells/int8_s0_sp0: frequencies [1, 10, 45]  test acc 1.000  all-pairs acc 1.000
cells/trit_s0_sp0: frequencies [6, 10, 25]  test acc 1.000  all-pairs acc 1.000
overlap cells/fp32_s0_sp0 vs cells/int8_s0_sp0: 1.00
overlap cells/fp32_s0_sp0 vs cells/trit_s0_sp0: 0.20
overlap cells/int8_s0_sp0 vs cells/trit_s0_sp0: 0.20
```

Arguments are seed, data split, format. torch's CPU random numbers can differ between processors, so another machine may start from a different init and land on different sets. What should hold anywhere is that int8 matches float32 and ternary doesn't. *Bound: we checked one seed on one machine.*

---

## Terms

- **Frequency set.** Transformers that generalize on addition mod p have been found to solve it with a few Fourier frequencies: they represent a and b as rotations at frequencies k and combine them (Nanda et al. 2023, "Progress measures for grokking via mechanistic interpretability", arXiv 2301.05217; Zhong et al. 2023, "The Clock and the Pizza", arXiv 2306.17844, found a second way of combining the same frequencies). Networks that only memorize the training pairs don't, which is why we compare only networks that learned (below). Which k's a network uses varies from run to run. `common.py` (`carve`) reads them off the outputs: take the logits on all 97 × 97 inputs, centre each row, average the entries that share the same value of (a + b − c) mod 97 for candidate answer c, Fourier-transform that 97-long average, and keep every frequency whose amplitude is at least 5% of the largest.
- **Learned.** The network gets at least 95% of all 9409 pairs right ("all-pairs acc"). We only compare sets from learned networks.
- **Quantized training.** Each weight matrix is split into blocks of 32 values, and each block is rounded to the format on every forward pass; gradients pass through the rounding unchanged (a straight-through estimator). Embeddings and unembeddings are quantized too; biases and activations stay float32.
- **Scales.** *absmax*: the block's largest |w| maps to the top level, so nothing is cut off. *mean|w|*: the top level sits at the block's mean |w|, so larger weights are clipped to it. Our ternary uses mean|w|, as BitNet b1.58 does, but per block of 32 and on weights only.

## Every format we tried

Seeds 0 to 3, split = seed, 12,000 steps, quantized from step 0. Code name is the third argument to `train.py`.

| format | code name | levels | scale | learned | overlap with float32 | overlap with ternary |
|---|---|---|---|---|---|---|
| int8 | `int8` | 255 | absmax | 4/4 | .94 | .20 |
| MX-FP4 (OCP) | `mxfp4` | 15 (4-bit float) | shared power-of-2 (the largest values can clip) | 4/4 | .56 | .21 |
| int4 | `int4` | 15 | absmax | 4/4 | .60 | .18 |
| ternary, absmax | `trit_amax` | 3 | absmax | 4/4 | .31 | .07 |
| 1-bit | `bin` | 2 | sign × mean\|w\| | 4/4 | .25 | .28 |
| ternary | `trit` | 3 | mean\|w\| (clips) | 4/4 | .20 | – |
| int8, clipped | `int8_mean` | 255 | mean\|w\| (clips) | **0/4** | not comparable | not comparable |

`int8_mean`: 3 of 4 networks never learned in 12,000 steps (test acc .02 to .11). Seed 2 nearly did (all-pairs .87, test .82) and landed exactly on that seed's ternary set, {4, 24, 37}. One network: suggestive, not evidence. `table.py` prints the row's means anyway (.26, .51).

**Machines.** float32, int8, MX-FP4 and ternary (`trit`) ran on one machine. `int4`, `trit_amax`, `bin` and `int8_mean` ran on other machines, each loading its seed's init file (`RO_INIT`), and no float32 network was trained on those machines. Floating-point differences over 12,000 steps could move a set on their own, so those four rows compare across machines without a control. (Our own rerun of `int8_mean` seed 0 on a third machine gave all-pairs .382 against the original .374, with the same set {6, 10}.)

## What we don't know

- **Why.** Two readings fit. (a) Error size: the further a format sits from float32, the less of the float32 set survives (int8 .94, the 4-bit formats .56 to .60, the coarsest .20 to .31; MX-FP4 is the only 4-bit row with a same-machine float32 control). (b) Clipping at mean|w| pulls toward one particular set. The test that holds 255 levels fixed and changes only the clip (`int8_mean`) mostly didn't learn, and the cross-format rows lack a same-machine control, so neither reading is separated. The coarse formats also disagree with each other (ternary absmax vs ternary: .07), so there may be no single "ternary set", only the float32 set knocked loose. We don't claim either reading.
- **Same algorithm?** We expect every network here uses the same kind of Fourier algorithm with different frequencies, as Li 2024 ("Mechanistic Interpretability of Binary and Ternary Transformers", arXiv 2405.17703) found binary and ternary networks learn algorithms similar to full precision. We didn't check that here.
- **Threshold.** Sets use a 5% amplitude cutoff; we haven't checked how overlaps move at 2% or 10%. Each run saves its checkpoints (none ship here), so a rerun lets you. Among the 28 learned networks, frequency 45 appears in 13 sets and 4 and 46 in 10 each, where sets of this size drawn at random would put a given frequency in about 2.5 (networks sharing a seed aren't independent, though). We haven't checked whether that's the readout or the networks.
- **Generality.** One toy task; one layer, 4 heads, width 128, MLP 512, no LayerNorm. Nothing here speaks to larger models or other tasks.
- **What would sink the claim:** more seeds where ternary keeps the float32 set about as often as int8 does.

## What we got wrong

Before the six-format run we wrote down six predictions with probabilities. Two failed: that ternary absmax would keep the float32 set (overlap at least .6; we gave it 30%, it got .31), and that 1-bit would land the ternary set (overlap at least .5; we gave it 35%, it got .28). One passed only on a technicality: that clipped int8 would move away from float32 (overlap at most .35; it got .26 but never learned). These predictions were committed to a private repository before the runs, so their timing can't be checked from outside.

## Setup

AdamW (lr 1e-3 after a 10-step warmup from 0, weight decay 1.0, betas .9/.98), full batch, 30% of the 9409 pairs for training, 12,000 steps, torch on CPU, one thread per network. The model predicts from the last ("=") position only. Sets and accuracies are measured on the quantized forward pass. One network took 25 to 29 minutes on one thread. Each run writes `cells/<format>_s<seed>_sp<split>/`: `log.json` (the set every 500 steps, so you can watch it get chosen) and a checkpoint every 1000 steps, about 13 MB per run.

## Files

- `common.py`, `train.py`: the code at the commit that ran the last of these networks (hashes in `SHA256SUMS`); the earlier float32, int8 and ternary runs used the same file without the formats appended at its end. Comments use internal names: "twin" = this model, "carve" = the frequency readout, "cell" = one trained network, "phase 7" = the run with `int4`, `trit_amax`, `bin` and `int8_mean`. `footprints` and `quantize` belong to experiments not described here. `train.py`'s docstring lists only three formats; every name in the table works. `RO_INIT` loads a per-seed init file; the `int4`, `trit_amax`, `bin` and `int8_mean` runs used one because they ran on other machines. Those files are not included.
- `keys.py`: prints each network's final set and every pairwise overlap, and flags networks that didn't learn.
- `table.py` and `receipts/sets.json`: the final set of all 32 networks behind the tables (extracted from the original score files, whose hashes it lists; `grid` = format, `keys` = frequencies), and the script that rebuilds every number above.

License: MIT (see `LICENSE`).
