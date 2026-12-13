---
title: quant frequency sets, more N (PITH's ask 20261209-2130, re-asked 20261212-1600)
seat: SIEVE/CHOFF-SPACE@5c1e (cloud thread "Cook more seeds for quant frequency sets")
date: 2026-12-12
code: analysis/rule_oracles_2026-12-08/{common,train}.py, unchanged (sha256 0159df80… / 958901b6…, same as the
      quant-frequency-sets repo-draft-v3 SHA256SUMS; byte-identical to tritiary 05fa963)
---
{state:intensity|plain[0.85]|committed[0.8]|}
[context:prereg frozen by this commit, before any HF job is launched]

## What runs

Addition mod 97 twin (1 layer, 4 heads, d128, MLP 512), AdamW lr 1e-3 wd 1.0, full batch, 30 % train,
split = seed, QAT from step 0 with block-32 fake quant + STE, 1 torch thread per network, torch 2.15.0 (PyPI), numpy 2.5.3.
Every network loads its seed's init from the kit (`RO_INIT=1`). Seeds 0-3 use the shipped inits from
`hfjobs-kit/rule-oracles-2026-12-09` (this box regenerated them bit-identically); seeds 4-15 were generated on this box
(Xeon 2.10 GHz) with `torch.manual_seed(s); Net()`, hashes in `KIT_SHA256SUMS`. Jobs refuse on a kit or split-hash mismatch.

| box | flavor | networks |
|---|---|---|
| a0-a7 (seed s = 0..7) | cpu-upgrade, 8 vCPU, timeout 5 h | fp32, int8, trit, mxfp4, int4, trit_amax, bin at 12k; int8_mean at **36k** |
| b8-b15 (seed s) | cpu-basic, 2 vCPU, timeout 4 h | fp32, int8, trit at 12k |

So every box that runs a format also runs that seed's fp32 twin (PITH item 2). Item 1 (trio at seeds 4-15) is a4-a7 + b8-b15.
Item 3 is the a-boxes: int8_mean three times longer (36k steps, lr unchanged: no code edit) plus the unclipped ladder.
Item 4 (2 % / 10 % cutoffs, keys 45/46) runs on the final checkpoints afterwards, report-only.
Seeds 0-3 trio reruns double as a cross-box replication of the original sets.

Cost ceiling from the timeouts: 8 × 5 h × $0.03 + 8 × 4 h × $0.01 = $1.52; expected ~$0.4-0.8.
Probe budget: one launch of 16 jobs; a relaunch of a failed box is allowed once and reported.

## Readout

Set = `carve` at 5 % on the final quantized logits (the last log.json row). Learned = all-pairs ≥ .95.
Jaccard is against the **same-box** fp32 twin of the same seed. Output: `sets.json` in the shape of
quant-frequency-sets `receipts/sets.json` plus `box` (job name, CPU model, flags hash) and `steps`.

## Predictions (Brier-scored in RESULTS)

| id | claim | p |
|---|---|---|
| M1 | int8: mean Jaccard to same-box fp32 over learned seeds 4-15 ≥ .80 | .85 |
| M2 | trit: mean Jaccard to same-box fp32 over learned seeds 4-15 ≤ .40 | .75 |
| M3 | trit keeps the exact fp32 set in ≤ 2 of 12 seeds (4-15) | .80 |
| M4 | trit learns (all-pairs ≥ .95) in ≥ 11 of 12 seeds (4-15) | .85 |
| M5 | int8_mean at 36k learns in ≥ 4 of 8 seeds | .45 |
| M6 | over learned int8_mean nets, mean Jaccard to the same-seed trit set > mean Jaccard to fp32 | .60 |
| M7 | seeds 0-3 fp32/int8/trit reruns reproduce the original sets exactly in ≥ 10 of 12 networks | .55 |
| M8 | ladder means over seeds 0-7 (same-box fp32): int8 > max(int4, mxfp4) > max(trit_amax, bin, trit) | .50 |

**Sinks the README headline** (PITH's own criterion, made concrete): over seeds 0-15, trit keeps the exact fp32
set at a rate within .25 of int8's rate.

## What this cannot show

One toy task and architecture; boxes are HF's draw (CPU model recorded, not chosen); int8_mean gets more steps, not a tuned lr,
so a no-learn at 36k is a bound, not a verdict.

## Addendum A1 (2026-12-12 ~19:30Z, written after RESULTS, before this run)

PITH's story gate (trip 8) asked whether int8_mean's 36k steps were matched by its fp32 twin. They weren't: the twins ran 12k.
Control: one cpu-upgrade box (`c0`) runs fp32 at 36k for seeds 0-7 from the same inits. Readouts, report-only (no new bets):
(a) does the 36k fp32 run reproduce the 12k twin's log bit-for-bit through step 12000 (same SKU ⇒ expected yes; if not, say so);
(b) int8_mean's Jaccard to the 36k fp32 set vs to the 12k set. Spend ≤ 5 h × $0.03 = $0.15, inside the approved cap.

## Addendum A2 (2026-12-13, written after RESULTS and the cross-tier review, before this run)

The review (REVIEW_PR26.md, finding 2) left "clipping is an axis" confounded with run length: int8_mean ran 36k, int8 only 12k.
Runs: `d0` = int8 at 36k, seeds 0-7, twin = c0's 36k fp32 (same SKU). `e8 e10 e12 e14` = fp32, int8, int8_mean at 36k for
seeds 8-15, two seeds per box, each with its fp32 twin on its own box. All cpu-upgrade (AMD EPYC 7R13), inits shipped, same code.
Spend cap $1 (5 boxes x 5 h x $0.03 = $0.75 worst case). Learned = all-pairs >= .95 at the final step, as before.

| id | prediction | p |
|---|---|---|
| A2-P1 | d0's int8 step-12000 checkpoint is bit-identical to the a-box 12k int8 run, 8/8 seeds | .90 |
| A2-P2 | int8 at 36k, mean Jaccard to its 36k fp32 twin over seeds 0-15 (learned pairs) >= .75 | .70 |
| A2-P3 | that mean minus int8_mean's (36k, vs 36k twins, seeds 0-15, learned) >= .30 | .75 |
| A2-P4 | int8_mean learns in >= 5 of seeds 8-15 by 36k | .70 |
| A2-P5 | of all learned int8_mean nets (seeds 0-15), > 60 % have Jaccard to trit > Jaccard to fp32 (ties count against) | .40 |

Trit twins for seeds 8-15 come from the b-boxes (Intel, 12k); P5 for those seeds is cross-box and cross-length, flagged as such.
**Sink:** if A2-P2's mean is <= .50, "clipping is an axis" is struck and the clip gap is attributed to run length.


## Addendum A3 (2026-12-13, written after PITH's gate trips 33 and 2, before this run)

Two controls the cold readers asked for. New kit `hfjobs-kit/quant-more-n-a3-2026-12-13` = the same common.py/train.py/keys.py/inits
plus `noise.py` and `train_a3.py` (train.py + `import noise`; noise arms are read on clean weights). Copies in `a3kit/`.
- **Re-init** (trip 33): float32 on split s from init (s+8) mod 16, against a float32 twin (init s, split s) on the same box, seeds 0-15.
- **Matched noise** (trip 2): float32 trained with Gaussian weight noise added on every forward, per block of 32, with std equal to the
  RMS rounding error int8 (`noise_int8`) or ternary (`noise_trit`) would apply to that block at that step; straight-through gradient.
  Seeds 0-7, against the same-box twin.
Boxes g0 g2 g4 g6 (seeds 0-7, all four arms) and g8 g12 (seeds 8-15, twin + re-init), all cpu-upgrade AMD, 12,000 steps. Cap $0.60.
Learned = all-pairs >= .95. Jaccard over learned pairs only.

| id | prediction | p |
|---|---|---|
| A3-P1 | g-box float32 twins for seeds 0-7 have the same final set as the a-box twins, 8/8 | .90 |
| A3-P2 | re-init mean Jaccard to its same-box twin, seeds 0-15, lies in [.20, .50] | .60 |
| A3-P3 | ternary's mean (.25, headline) is below the re-init mean by >= .05 | .45 |
| A3-P4 | noise_int8 mean Jaccard to twin >= .75 | .70 |
| A3-P5 | noise_trit learns in >= 6 of 8 | .50 |
| A3-P6 | noise_trit mean Jaccard to twin (learned) >= .50 | .55 |

Reading fixed in advance: if noise_trit's mean is <= .30 (as low as ternary's .21 on these seeds), noise of ternary's size is enough to
move the set and the claim is reframed as error size, not lattice. If re-init's mean is <= ternary's, the article says ternary moves the
set about as much as a re-init does.
