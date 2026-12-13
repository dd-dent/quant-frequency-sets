# Independent review of the more-seeds analysis (2026-12-13)

*Shipped verbatim except for this header, path names, the line below and a few lab names replaced with plain descriptions (marked [ ]). The reviewer read the analysis in a private repository; its files are this repository's `analysis/` and `receipts/`. All findings below were fixed before release: the scoring scripts skip the 36k twins, and the article's wording follows findings 2-8.*
Reviewer: an AI model of a different tier from the one that wrote the analysis. Read-only; re-derived from the raw run logs.

## Verdict: PASS WITH FIXES
Every headline number re-derives exactly. PREREG predictions and thresholds are unchanged since a2fbe4a (diff shows only the A1 addendum). No pairing, seed-range or learned-gate bug in the committed outputs. The fixes are wording overreach plus one latent code hazard.

## Re-derivation (all match)
- Ran score.py on a0-a7 + b8-b15 with the v3 sets.json as ORIG: output is byte-identical to score.txt. My sets.json equals the committed one (88 = 88).
- Headline: int8 .84, exact 8/16, J to trit .26. trit .25, exact 0/16. Sink test: .50 vs .00, gap .50 > .25, so it holds.
- Ladder (seeds 0-7), M1-M8, Brier: .86/.62/.61/.28/.22/.21 reproduce. Brier is .1453 by hand.
- int8_mean: learned 7/8, J to fp32 .37, J to trit .43. Against the 36k twin (c0) .382 over 7 nets (reported .38).
- A1(a): 0 mismatched log rows over all 25 shared rows, 8/8. fp32 sets 12k vs 36k are equal in 7/8; seed 2 drops 12 and 45.
- Seeds 0-3 rerun: the 3 misses are as stated (fp32 s2 22 to 12; int8 s3 loses 19; trit s3 gains 4).
- cutoffs.txt, the 45/46 counts (20/19 of 87; fp32 only 4/3, chance 1.4) and established_measures.txt medians all recompute from the raw data.
- Twin pairing is correct: a-box for seed < 8, b-box otherwise. Last-row steps are 12000 (36000 for int8_mean). Every "learned" Jaccard is gated on all-pairs >= .95 for both nets.

## Findings, by severity

### 1. (medium, code) Latent twin-overwrite when c0 is in OUTDIR
- score.py:15-26 and :28 key networks by (grid, seed). c0's cells are named fp32_s{0-7}_sp{s}, so with c0 present (figures.py's docstring says OUTDIR includes c0) the 36k twins silently replace the 12k twins.
- Result when I included c0: 96 networks; trit .26 (not .25); int4 .63 (not .62); mxfp4 .60 (not .61); trit_amax .26 (not .28); trit ladder .22 (not .21).
- The committed score.txt and sets.json are correct because they were made before c0 existed, so nothing published is wrong. But "run score.py on [the storage copy of the outputs]" now gives different numbers. cutoffs.py:19 (R keyed (g,s)) has the same hazard.
- sets.json also omits the 8 c0 networks, so A1's 36k twin sets are only in figures_data.json.
- Fix: key by (box, grid, seed) or skip c0, and say so in the docstring.

### 2. (medium, overreach) "Clipping alone" at 255 levels ([the results note's] "Reading")
- It compares int8 at 12k with int8_mean at 36k. A1 step-matches only the twin; its own bound says int8 was not rerun at 36k. int8_mean at 12k is mostly not learned (all-pairs .997/1.0 for s5/s6 and .87 for s2; the other five are .31-.38), so it can't be matched at 12k either.
- "Clipping alone" should read "clipping plus 3x training"; the clip-as-axis claim is confounded with run length and with learning late.

### 3. (medium, overreach) "Leans toward trit" (M6)
- n = 7, J .43 vs .37 (.38 vs the 36k twin).
- Per seed, trit is closer in 3 (s2, s4, s5), fp32 is closer in 3 (s3, s6, s7), and s0 is a tie.
- The mean is carried by s2, where the set equals trit's exactly ({4,24,37}): .29 vs 1.0.
- The unlearned s1 (also exactly trit's set, J 1.0) is excluded from the mean, per the gate.
- The M6 outcome ✓ is correctly scored per PREREG; the interpretation "leans trit" is not supported beyond "no closer to fp32 than to trit".

### 4. (low-medium, overreach) 45/46 "it's there in the networks"
- 46 (20) and 45 (19) are not distinguishable from the general non-uniformity of key use: 25 (18), 17 (18), 10 (17) and 24 (17) are similar.
- In fp32 alone, key 10 appears in 5 nets, more than 46 (4) or 45 (3).
- The "chance 7.6 / 1.4" baseline assumes uniform keys, which the data reject.
- Nets sharing a seed are non-independent ([the results note] admits this).
- readout_check shows carve on pure noise returns about 47 of 48 keys, so the learned gate does all the work. Its planted-set test (300/300) shows carve doesn't add 45/46, which is fine, but [the results note] never cites readout_check, although its commit says it answers [an editor's review item].
- Suggest citing it and softening to "no evidence this is artefactual; no evidence it is special".

### 5. (low-medium, confound) CPU vendor, seed half and box size are collinear
- a0-7 = AMD 8 vCPU; b8-15 = Intel 2 vCPU. int8 J is .864 AMD vs .823 Intel; trit .208 vs .302.
- The headline (exact 4/8 vs 0/8 on each vendor) is robust to this, but the .25 trit mean mixes two different populations (.21 / .30).
- [the results note]'s Bounds paragraph states the confound; the headline table does not stratify.
- M1 passes narrowly: the s4-15 mean is .815 against a .80 threshold, and the table gives no values for M1 or M2. M1 is on seeds 4-15 only; the 8 AMD seeds are 0-7.

### 6. (low, factual) "7/8 by step 25-29k"
- First all-pairs >= .95 steps are s5 9.5k, s6 9.5k, s2 12.5k, s3 21.5k, s0 22k, s7 25.5k, s4 28.5k.
- The range is 9.5k-28.5k, not 25-29k.
- Also, s5 ends at .997. At 12k the learned count is 2/8, which supports "needs more steps" but isn't stated.

### 7. (low) "int8 misses are one or two weak keys"
- True for 7 of the 8 misses. s15 differs by 3 keys ({3,7,15} vs {8,13,15,25}-type shifts; J .5).

### 8. (low, established_measures.py, post hoc and not cited in [the results note])
- restr_te uses alpha/phi that carve fits on all 9409 pairs, including the test split, so "restricted loss on test" isn't held out.
- Zhong measures are from memory (flagged in the txt).
- grad_sym falls from .31 (fp32@12k) to -.01 (fp32@36k), so cross-format medians at different step counts (int8_mean@36k vs 12k formats) are step-confounded. The txt does separate the @36k rows.
- No numeric error found; carve=emb and the medians match.

## PREREG adherence
- Predictions, p values, thresholds and the sink criterion in [the results note] and score.py (P dict) match the frozen PREREG exactly.
- score.py was committed after the prereg (16:27 vs 16:24), before the jobs finished. It was smoke-tested on a fake box.
- Addendum A1 was committed 19:17:55, before c0 started (19:18), and is labelled report-only. Its readouts (a) and (b) are both reported.
- Labelled as post hoc or report-only: A1, cutoffs, readout_check, figures and established_measures. The "Reading" paragraphs (clip axis, "both of v3's readings") are interpretation of the preregistered M8/M6 numbers; the clip-as-axis reading is the least safe (finding 2).
- No unflagged deviation found. Spend ($0.625 plus $0.11 = $0.74) was not independently checked.
