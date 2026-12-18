# Blood types: how a tiny transformer picks its Fourier frequencies, and what quantized training does to the pick

*Authors: Ambi; Claude (Anthropic) instances; QUIRE (OpenAI Codex). Who did what: [CREDITS.md](CREDITS.md).*

*"Blood type" is the lab's nickname for a network's frequency set (Method defines the set).[¹](#notes) Each number belongs to the run that measured it.*

*How to read this. Sections 2 to 4 rest on the code and data in this repository. Section 1 rests on the 4-seed sets in its [`receipts/`](receipts) plus two private runs, marked where they occur. The last section, "Lab notes", summarises earlier runs whose code and data are not in the repo. Read it as context, not as evidence.*

---

## The first screen

![Figure 1](figs/fig1_int8_vs_trit_n16.png)
*Figure 1. Each mark is one seed: how much of a float32 network's frequency set was kept by the same network trained in int8 (blue) or ternary (orange), from the same init on the same data. Grey: a float32 network from a different init (Section 3). Every network learns the task.*

**Claim.** Take a one-layer transformer that learns addition mod 97, and train copies of it from the same random init on the same data split, each with a different weight format. With int8 weights it mostly learns the same set of Fourier frequencies as with float32. With ternary weights (each weight in {−1, 0, +1} times a per-block scale, clipped at the block's mean |w|) it learns the task just as well, but keeps only a little more of float32's set than a float32 network started from a different init: .25 against .15, higher in 10 of 16 seeds, a sign test p ≈ .09, so suggestive and not established (Section 3). Noise the size of ternary's rounding error moves the set about two-thirds as far as ternary does, so the size of the error alone doesn't account for it.

**Number.** Each quantized network is compared with its **twin**: a float32 network trained on the same machine from the same init and split. Across 16 seeds, int8 overlaps its twin at a mean Jaccard of **.84**, and 8 of the 16 have exactly the twin's set. Ternary overlaps at **.25**, and 0 of the 16 have the exact set. All 32 networks learn the task. A float32 network from a different init on the same split overlaps its twin at **.15**. *Bound: one toy task, one architecture. A set holds 2 to 6 frequencies, so a single frequency moves an overlap by .5, or by .67 for the one 2-frequency set (ternary, seed 6). Seeds 0-7 ran on AMD machines and seeds 8-15 on Intel. Every network shared a machine with its twin.*

**Command.** The [README](README.md) has the command that reproduces seed 0. It runs one CPU thread per network, three networks at once, about 25 minutes on a machine with 3 free cores.

**Compare with your own twin, not with our sets.** We expect your int8 network to mostly match your float32 network and your ternary network mostly not, on any machine, so compare each of your networks with its own twin.[²](#notes)

At 4 seeds, the int8 number was **.94**, with 3 of 4 identical. At 16 it softened to .84. Sections 1 and 2 follow both numbers.

---

## Method

- **Model and training.** One layer, 4 attention heads, width 128, MLP width 512, no LayerNorm. The input is a, b, "=", and the network predicts a + b mod 97 from the "=" position. Training uses AdamW with lr 1e-3 after a 10-step warmup, weight decay 1.0 and betas .9/.98. It runs full-batch on a random 30 % of the 9,409 pairs, on CPU in float32, for **12,000 steps** unless noted (the long int8 runs in Section 2: 32,000-36,000; Lab notes C: 10,000).
- **Quantized training.** Each weight matrix is cut into blocks of 32 values. On every forward pass, each block is rounded to the format. Gradients pass through the rounding unchanged (a straight-through estimator). Biases and activations stay float32.
  - *absmax* scaling maps the block's largest |w| to the top level, so nothing clips.
  - *mean|w|* scaling puts the top level at the block's mean |w|, so larger weights clip. This is BitNet b1.58's scale rule, but BitNet applies it per tensor, and we apply it per block of 32.
  - MX-FP4 shares one power-of-two scale per block. The top representable value is 6 × scale, so the block's largest values can sit above it and clip.
- **The readout (the frequency set).** Following Nanda et al. 2023 (arXiv 2301.05217), a network can add mod p by rotating a and b at a few frequencies k. We read those frequencies from the logits. On our 96 final networks, this readout gives the same set as Nanda et al.'s embedding-based one in 94 cases (Section 4):
  1. Take the logits for all 97 × 97 inputs and every candidate answer c (0-96). Subtract each input's mean logit.
  2. For each residue d = (a + b − c) mod 97, average the centred logits that share it. This gives a 97-long profile g(d).
  3. Fourier-transform g and take the **amplitude** at each frequency k = 1-48. For p = 97, 48 is the highest distinct frequency.
  4. Keep every frequency whose amplitude is at least **5 %** of the largest.

  ![Figure 0](figs/fig0_what_a_set_is.png)
  *Figure 0. Seed 0: each bar is how strongly a network uses one frequency; the tall ones, above the 5 % line, are its set.*

- **Learned** means at least 95 % of all 9,409 pairs answered right. Training sees only 30 % of them, so a network can pass only by answering about 93 % of the unseen pairs correctly. Sets are compared only between learned networks. Where we read a set off an unlearned network, we say so and give its accuracy. The 95 % bar is our choice. Section 4 checks it against established progress measures, and they put the transition at about the same step.
- **Overlap** is Jaccard: frequencies shared, divided by frequencies in either set.
- **Bets.** Before most runs we wrote down predictions with a probability ("we gave it 70 %"). We score them with the Brier score, the mean squared error of those probabilities: 0 is perfect, and .25 is what saying 50 % every time would get.

---

## 1. The headline that failed review (Dec 8-9)

Earlier runs (Lab notes A and B, private) suggested the set is chosen in roughly the first hundred steps. If so, training quantized from step 0 changes the conditions under which it is chosen. int8 (absmax) kept float32's set. Ternary (mean|w|) picked a different one, and still learned.

One image stuck with us: **polymorphs**, as in chocolate. The fat is the same, but it can crystallize into different packings. The split is the mould, and we first read the number format as deciding which packing forms. One private follow-up fit the image. With full-batch training, none of the networks in that follow-up left its set. If we add noise to each step, scaled to the weights' size, the set survives up to a scale of .05 and is gone by .07, like a melting point. *Bound: 4 networks per arm.*

Then came an axis test, to separate *how many levels* a format has from *whether it clips*. Clipped int8 (255 levels, top at mean|w|) learned in **none of 4** runs at 12,000 steps. The best reached all-pairs .87, below the bar. Read off those unlearned networks anyway, their sets looked like ternary's; but the readout returns almost every frequency on structureless logits ([`analysis/readout_check.py`](analysis/readout_check.py)), so a set read off a network that hasn't learned means little. Unclipped ternary and 1-bit each ended somewhere else.

**The headline we wrote: "the set is decided by the lattice's shape, not its bit count."**

**It failed review.** The first unbriefed reader found three problems. First, the headline contradicted its own table. Unclipped formats lost overlap steadily as they got coarser (int8 .94, the 4-bit formats .56-.60, the coarsest .20-.31), which looks like error size, not shape. Second, the size of the perturbation was an untested alternative (Section 3 tests it). Third, there was no baseline. Two float32 networks with different seeds *and* splits overlap at only .08 here, against .044 for random pairs in an earlier, larger sweep (Lab notes A), so the table needed that row. A later reader found two more problems. "Clipped int8 never learned" was wrong as written: seed 2 reached .87, just under the bar, and its set was exactly that seed's ternary set, {4, 24, 37}. And the rows run on other machines had no float32 twin on those machines.

**What survived was the narrow claim.** At 4 seeds, overlap with float32 was int8 **.94** (3 of 4 identical), ternary **.20** (all 4 learned), and the different-seed-and-split baseline **.08**. "Why" stayed open.[³](#notes)

---

## 2. More seeds (Dec 12)

The narrow claim rested on 4 seeds, and we wanted more before anything went public. The run was specified on Dec 9 and ran on Dec 12. We preregistered it before launch, with 8 predictions and a sink test. The preregistration is in [`receipts/PREREG.md`](receipts/PREREG.md). It was frozen as a commit in a private repository, so its timing can't be checked from outside. It ran on 16 rented cloud CPU machines on Hugging Face Jobs, 8 "CPU Upgrade" machines (8 vCPU, AMD, $0.03/h) and 8 "CPU Basic" (2 vCPU, Intel, $0.01/h), for **$0.63** in total, plus $0.11 for the step control below ($0.74). Each machine trained its own float32 twins. Each 8-vCPU machine held one seed's full ladder of 8 formats, which is why the ladder covers seeds 0-7. That makes 88 networks: 16 seeds × 3 formats, plus 8 seeds × 5 more formats. The step control below adds 8 more, 96 in all, and the run-length control later in this section adds 40 (136 in [`receipts/more_n.json`](receipts/more_n.json)). Seeds 0-3 of these doubled as reruns of the original 4-seed networks.

**The sink test, and when it was set.** The claim fails if, over seeds 0-15, ternary keeps the exact float32 set at a rate within .25 of int8's. Our reviewer set that threshold after the 4-seed results were known, and it counts exact matches only, which depend on the 5 % cut. The mean overlaps (.84 vs .25) are the steadier comparison.

| | learned | overlap with twin | exact twin set |
|---|---|---|---|
| int8 | 16/16 | **.84** | 8/16 |
| ternary | 16/16 | **.25** | **0/16** |

The test doesn't fire: the gap in exact-match rates is .50.

Figure 1, at the top, shows every seed.

**The softening belongs in the result.** At 4 seeds int8 was .94, with 3 of 4 identical. At 16 seeds it is .84, with half identical. Seven of its eight misses differ by one or two frequencies, and seed 15 by three. They are not always weak ones: in seed 7 float32's {10, 22, 31, 36} became int8's {22, 31, 32, 36}, where 10 had 64 % of its network's largest amplitude and 32 has 85 % ([`receipts/more_n.json`](receipts/more_n.json) lists every frequency's relative amplitude). Ternary's closest approach came from the other side: at seed 15 it kept 4 of float32's 5 frequencies (.80). The claim holds, softer than we first wrote it.

![Figure 2](figs/fig2_sets_by_seed.png)
*Figure 2. One row per seed, one mark per frequency in the set. A blue ring around a black square: int8 kept float32's frequency. Orange diamonds are ternary's set.*

**The format ladder** (seeds 0-7, AMD machines, twin on the same machine):

| format | levels | clips? | steps | overlap with twin |
|---|---|---|---|---|
| int8 | 255 | no | 12k | .86 |
| int4 | 15 | no | 12k | .62 |
| MX-FP4 | 15 | the largest values can | 12k | .61 |
| ternary, absmax | 3 | no | 12k | .28 |
| 1-bit (sign × mean\|w\|) | 2 | n/a: one magnitude per block | 12k | .22 |
| ternary (mean\|w\|) | 3 | yes | 12k | .21 |
| int8 | 255 | no | **32k** | **.81** vs a 32k twin (seeds 0-7; .79 over seeds 0-15) |
| int8 clipped at mean\|w\| | 255 | yes | **36k** | **.38** vs a 36k twin (seeds 0-7, 7 of 8 learned; .33 over seeds 0-15) |

![Figure 3](figs/fig3_format_ladder.png)
*Figure 3. Further right = more of float32's set kept. Bars are means, dots are seeds. Hatched bars clip at the block's mean |w| (MX-FP4 can also clip its largest values, but by a different rule, so it isn't hatched); grey bars are the float32 controls of Section 3.*

**Coarseness is clearly an axis.** Among the unclipped formats at 12,000 steps, overlap falls from .86 to .62 to .28 as the format coarsens.

**Clipping is an axis too.** At 3 levels the clipping contrast is small (ternary absmax .28 against ternary mean|w| .21). At 255 levels it is large. The first run compared clipped int8 at 36,000 steps against a 12,000-step twin, which was a mismatch, so we added a step-matched control, also preregistered before it ran (addendum A1 in [`receipts/PREREG.md`](receipts/PREREG.md)). That control is float32 twins run for 36,000 steps from the same inits, on another machine of the same kind (AMD EPYC 7R13), for $0.11. Through step 12,000 the 36k twins were **bit-identical** to the original twins in all 8 seeds, both checkpoint and log. By 36,000 steps, 7 of 8 still had the same set, and seed 2 had dropped its two weakest frequencies, 12 and 45 (6 % and 23 % of its largest amplitude). Against these step-matched twins, the learned clipped int8 networks overlap at **.38** (.37 against the 12k twins).

That still left clipping confounded with run length, because unclipped int8 had only run 12,000 steps. So we preregistered one more run (addendum A2): plain int8 to 36,000 steps for all 16 seeds, and clipped int8 for seeds 8-15, each beside its own float32 twin, on 5 more AMD machines for $0.70. One machine ran slower than we estimated and hit its 5-hour limit at about 32,000 steps, so seeds 0-7 are read at step 32,000 against their twins at the same step. That is a deviation from the preregistration. Seeds 8-15 ran the full 36,000 and give the same overlap at 32,000 and at 36,000 (.77), so the cut doesn't change the result. Run long, plain int8 keeps **.79** of the twin's set (7 of 16 exact; it was .84 at 12,000 steps) and clipped int8 keeps **.33** (14 of 16 learned). With run length matched, clipping at 255 levels still takes overlap from about .8 to about .3.

The run-length control's other predictions: the long int8 run matched the 12,000-step run bit for bit at step 12,000 (8 of 8, checked on the checkpoints, which aren't shipped; in [`receipts/logs.json`](receipts/logs.json) their sets agree), long int8 kept at least .75 (.79), the clipping gap was at least .30 (.46), and clipped int8 learned in at least 5 of seeds 8-15 (7). All four were right; the fifth bet, on ternary, is below. Brier .083 over the five. "Not bits" stays struck. Both coarseness and clipping move the set. *Bound: these comparisons are at the same step, not the same time since learning. Clipped int8 passes the 95 % bar at about 22,000 steps and float32 at about 7,500 (Section 4), and sets keep narrowing after that (Figure 4), so part of any gap could be how long each network has had to settle.*

**A loss partly overturned.** "Clipped int8 didn't learn" was part of the review failure. With three times the steps, it learns in **7 of 8** seeds. Only 2 had learned by 12,000 steps; the rest crossed the bar anywhere from 12,500 to 28,500. The learned ones sit about as close to ternary's sets (.43) as to float32's (.37 against the 12k twins, .38 against the 36k twins). Per seed, ternary is closer in 3, float32 in 3, and one is a tie, so the mean leans on seed 2. Seed 2 again lands exactly on ternary's {4, 24, 37}. Seed 1 stalled below the bar (all-pairs .69); read off anyway, its set is exactly ternary's {24, 29, 33}, though a set read off an unlearned network is weak evidence. Unclipped and clipped ternary share little (.11), so no single "ternary set" exists either. Over all 16 seeds (addendum A2) we gave 40 % to more than 60 % of learned clipped networks sitting closer to ternary than to float32. For seeds 8-15 this compares across machines and lengths (clipped int8 ran 36,000 steps on AMD, ternary 12,000 on Intel), as the preregistration flags. It came out 8 of 14 (57 %), a lost bet: clipping at 255 levels moves the set away from float32 without simply turning int8 into ternary.

![Figure 4](figs/fig4_seed2_over_training.png)
*Figure 4. Seed 2, the set read every 500 steps, on one time axis (float32 and ternary ran 12,000 steps); faint marks are before the network learned. The set narrows as the network learns, and clipped int8 settles on ternary's {4, 24, 37}.*

**A lost bet.** We gave 55 % to the seeds 0-3 reruns, from the original inits, reproducing at least 10 of 12 sets exactly. They reproduced 9. Two of the three misses were frequencies just above the 5 % cut (5.7 % and 5.4 %); the third one's amplitude wasn't recorded in the first run. This drift is why every comparison here is to a same-machine twin. (These reruns are the one comparison in this section that needs the private 4-seed checkpoints. [`receipts/sets_n4.json`](receipts/sets_n4.json) has their sets.) Over all 8 predictions, Brier was **.145**, with 7 right.

**Readout checks.** Re-reading every network at a 2 % or 10 % cut instead of 5 % moves each mean overlap by at most .03 ([`analysis/cutoffs.py`](analysis/cutoffs.py); it reads the final checkpoints, which aren't shipped, so it needs a rerun). Across all 16 seeds, two float32 networks with different seeds and splits overlap at .06.

*Bounds: vendor (and machine size) is confounded with seed half (0-7 AMD EPYC 7R13, 8-15 Intel Xeon 8375C), but never within a twin. Ternary's overlap is .21 on the AMD half and .30 on the Intel half, int8's .86 and .82; the exact-match counts (int8 4 of 8, ternary 0 of 8) hold on each half. Clipped int8 got more steps, not a tuned learning rate.*[⁴](#notes)[⁵](#notes)

---

## 3. Two controls the readers asked for (Dec 13)

Two cold readers of an earlier draft pushed on the baseline. Two float32 networks with a different seed *and* split share almost nothing (.06), so beating that bar says little. The fair question is how much of the set survives a smaller change: the same split from a different init. They also asked whether ternary does anything beyond adding noise of its size, the question Section 1's first reviewer raised and we had left open. We preregistered both controls (addendum A3 in [`receipts/PREREG.md`](receipts/PREREG.md)) and ran them on 6 more AMD machines, each with its own float32 twins, for 48 networks.

- **Re-init.** float32 on split s from the init of seed s + 8 (mod 16), compared with the twin from init s, seeds 0-15.
- **Matched noise.** float32 trained with Gaussian noise added to its weights on every forward pass, per block of 32, with the same RMS size as the rounding error int8 or ternary would apply to that block at that step. Gradients pass through, as in quantized training, and the set is read from the clean weights.

| compared with the same-machine float32 twin | seeds | learned | overlap | exact |
|---|---|---|---|---|
| int8 (Section 2) | 0-15 | 16/16 | .84 | 8/16 |
| float32 + int8-sized noise | 0-7 | 8/8 | **.79** | 3/8 |
| float32 + ternary-sized noise | 0-7 | 8/8 | **.48** | 0/8 |
| ternary (Section 2) | 0-15 | 16/16 | .25 (.21 on seeds 0-7) | 0/16* |
| float32, different init, same split | 0-15 | 16/16 | **.15** | 0/16 |
| float32, different seed and split | 0-15 (mean of 120 cross pairs) | | .06 | |

*\*Seeds 8-15: ternary ran on Intel machines and is compared with its Intel twin; the re-init control ran on AMD with an AMD twin. For seeds 11 and 15 the two machines' float32 twins differ by one frequency, and seed 15's ternary set is exactly its AMD twin's set. So the twin itself moves, between processor families, by about as much as the gap between ternary and re-init.*

Figure 3, in Section 2, shows the control arms beside the formats.

- **The re-init bar is lower than we expected.** We gave 60 % to the re-init landing between .20 and .50 (our earlier sweep in Lab notes A had .32, mostly read before networks had learned). It landed at .15. (The .32 came from a sweep at three weight decays where only 21 % of networks had reached 99 % accuracy, so most sets were read before they settled. The .15 is learned networks on this recipe, scored like every other row here.) Ternary's .25 is above it, not below: higher in 10 of 16 seeds and lower in 3, with 3 ties. Scored against the same AMD twin for every seed, the count is the same, 10 to 3. A two-sided sign test on 10 against 3 gives p ≈ .09, so the difference is suggestive, not established. We had given 45 % to ternary sitting clearly below a re-init, and lost. So ternary keeps only a little more of float32's set than starting over from a different init does, if any.
- **Noise of ternary's size moves the set about two-thirds as far as ternary.** Ternary-sized noise kept .48 of the twin's set, against .21 for ternary on the same seeds, and kept more in **8 of 8** seeds (two-sided sign test p ≈ .008). Its sets overlap ternary's at only .23, so the noise doesn't push toward ternary's frequencies either. We had fixed in advance that a noise arm at .30 or below would mean "it's only the size of the error"; at .48 it doesn't. int8-sized noise (.79) behaves much like int8 (.86).
- **The twins reproduced again.** The 8 float32 twins for seeds 0-7, on different machines of the same AMD model, matched the main run's twins bit for bit, log row for row.
- **Bets.** 3 of 6 right (Brier .203). Lost: the re-init band, ternary below re-init, and ternary-sized noise at .50 or more (.48).

*Bounds: the noise is drawn fresh on every forward pass and the set is read on clean weights, while a lattice's error is a fixed function of the weights. So the noise matches the error's size but not its direction or its correlation from step to step, and "size alone doesn't account for it" is as far as this goes. 8 seeds for the noise arms. As in Section 2, every row is read at the same step, not the same time since learning: formats pass the 95 % bar at different steps (Section 4), and sets keep narrowing after that (Figure 4). Receipts: [`receipts/controls.json`](receipts/controls.json), `noise.py`, `train_a3.py`, [`table.py`](table.py).*

---

## 4. Checks against established measures (Dec 13)

A reader asked whether our readout and our "learned" bar were home-made. Both are partly ours, so we checked them against the progress measures of Nanda et al. (2023), a paper that used this same architecture. Every network of the main run (the 96 in Sections 1-2 before the run-length control) saved a checkpoint every 1,000 steps, and we measured all 1,632. *These checks were not preregistered.*

- **The readout agrees with Nanda et al.'s.** Nanda et al. (2023) find a network's key frequencies in its embedding matrix: Fourier-transform the embedding over input tokens and rank frequencies by norm. Our carve reads them from the logits instead. For each network we took the top-n frequencies by embedding norm, where n is the size of the carved set, so this compares which frequencies, not how many. On the final checkpoint the two sets are identical in **94 of 96 networks**. Both misses are absmax-ternary networks (6 of 8 agree there). In every format they agree well before the network passes our 95 % bar.
- **The 95 % bar lands where the other markers do.** Median step at which each marker is first reached (checkpoints every 1,000 steps):

| format | passes 95 % | carved set stops changing | embedding Fourier Gini reaches half its final value |
|---|---|---|---|
| float32 | 7,500 | 7,000 | 7,000 |
| int8 | 8,000 | 8,500 | 7,000 |
| ternary | 5,000 | 3,000 | 4,000 |
| int8 clipped (36k run) | 22,000 | 20,500 | 18,500 |

  Ternary fixes its frequencies about 2,000 steps before it passes the bar. Nanda et al.'s restricted loss (test loss using only the key frequencies; ours rebuilds the logits from amplitudes fit on all pairs, so it is not strictly held out) ends near zero in every format, which is partly built in because our readout fits on those same logits; their excluded loss (train loss with them removed), which ends high, is the informative half. So every network, in every format, leans on its key frequencies, with the caveat that the restricted loss isn't held out.[⁶](#notes)

---

## What we don't know, and one question

- **Why coarseness and clipping move the set.** We have two axes and no mechanism for either.
- **Same algorithm?** We expect every network here to run the same kind of Fourier algorithm on different frequencies, as Li 2024 (arXiv 2405.17703) found for binary and ternary transformers. We haven't checked. Zhong et al. (2023, "The Clock and the Pizza") give metrics that tell two such algorithms apart; we couldn't verify our implementation of them against the paper, so we report no numbers.
- **Generality.** The headline rests on one layer and one toy task.
- **Frequencies 45 and 46** turn up a little more often than most (in 19 and 20 of the 87 learned sets), but 25, 17, 10 and 24 are close behind (17 to 18 each), networks that share a seed aren't independent, and the use of frequencies is far from uniform. Probably nothing. A test on synthetic logits ([`analysis/readout_check.py`](analysis/readout_check.py)) shows the readout doesn't add them, though it only plants signals of the shape the readout looks for.

---

**Losses on the record, in order** (the runs behind Sections 1-4; each lab note lists its own lost bets):
- the step-0 predictor's failure to transfer to a language model (Lab notes A and D);
- "ternary commits late", and its bet (Lab notes B);
- "shape, not bits" failing review (Section 1): "not bits" stays struck, and Section 2 restores "clipping matters", alongside coarseness;
- "clipped int8 never learned" (Section 1), overturned with more steps in Section 2;
- Ambi's .82 bet that composite moduli would form no set, and two more bets there (Lab notes D);
- the softening from .94 to .84, and the 9-of-12 rerun bet (Section 2);
- the bet that clipped int8 sits closer to ternary than to float32 in most seeds (Section 2: 8 of 14);
- three of the six control bets (Section 3), including our guess that ternary would sit clearly below a re-init.

---

## Lab notes: evidence not in the repo

*These runs shaped the questions above. Their code, data and preregistrations live in a private lab notebook, and nothing in the repo lets you check them. Each note keeps its bounds and lists its lost bets.*

### A. The data split, not the init, picks the set (Dec 5)
First we asked what decides the set in plain float32.

- **What we found.** In an earlier sweep on a related implementation of this task (2,363 float32 networks across three weight-decay settings), we compared sets within the 751 networks at weight decay 1.0, which is the setting used here. Networks that shared a split but not an init overlapped at **.32**. Networks that shared an init but not a split overlapped at **.036**, and a random pair at .044 (8,568 pairs). So in that sweep an init alone carried nothing beyond chance across splits, and a shared split carried some of the set. *Bound: only 21 % of those networks had reached 99 % test accuracy by the end of their run, so most of these sets were read before the network had fully learned.*
- **A step-0 predictor.** We averaged the very first gradient on the embedding matrix over many random inits and Fourier-transformed it. Its spectrum predicts which frequencies are *common* for that split across seeds. Spearman ρ was .84 on the split where we found it, and a preregistered test on two fresh splits passed at ρ = .77 and .69. For a single network, the same gradient flags its eventual frequencies at AUC .76. *Bound: 71 learned networks across 3 splits.*
- **The choice comes early.** At step 100 the embedding's spectrum already picks out the final set at AUC .98, and its top frequencies hold 73 % of the final set. The network passes the 95 % bar thousands of steps later.
- **Lost bets.** In the sweep, four of its preregistered predictions failed (Brier .258).

### B. "Ternary commits late", struck by its own follow-up (Dec 5-6)
A choice made in the first hundred steps might be swayed by tiny numerical differences in that window. Cloud machines supply those differences for free, because a different math-library code path, vector width or thread count changes the low bits of every sum. We used that on purpose. On a single Intel Xeon (Granite Rapids) machine, environment settings switched the math library's code path and vector width, which emulates other processors, and we switched them during a run.

- **Run 1.** Of the 15 perturbed float32 runs, 13 kept their exact set. Of the 9 perturbed ternary runs, 7 changed. (The run's headline text said 6. Recounting its table gives 7, and we use the recount. The table is in our private lab notebook, so you can't check it here.) That part held up. Our explanation did not. At step 100, the ternary embedding's top frequencies held only 33-75 % of its final set, so we wrote **"ternary commits late"**: the choice stays open longer, which gives a perturbation more time to work.
- **Run 2 killed the explanation.** We started the same perturbation at step 100, 500, 1000 or 2000 instead of step 0. The ternary set held in **24 of 24** runs, and only a perturbation from step 0 changed it. The 33-75 % had measured how *visible* the set was at step 100, not when it was *decided*. For ternary, the decision falls inside the first 100 steps. For float32 we have only A's step-100 numbers and six runs on two seeds (all kept their set; only half the planned float32 runs landed). We retracted the claim and lost the bet on it: we gave "a perturbation from step 100 flips at least 2 of 3 ternary runs" 70 %, and it flipped 0 of 3. Run 2's bets scored a Brier of .25, no better than always saying 50 %.
- **Other lost bets.** We expected bfloat16-style rounding to flip float32 sets; it flipped 0 of 3 and 1 of 3. A third run's main bet also failed.

*Bound: emulated processors on one machine, 3 seeds.*

### C. Someone else can decide the set (Dec 9-10)
B put the decision in the first hundred steps. Does it have to be the format that makes it?

- During the first **100 steps only**, we added a fixed pattern to the residual stream, shaped like a chosen frequency set. The weights were never edited. After that came 9,900 plain steps, 10,000 in total. In these runs the push decided the set, against the format:
  - A ternary network pushed toward float32's usual set ended close to it (Jaccard .87, 2 of 4 exact; .24 unpushed).
  - A float32 network pushed toward ternary's usual set ended on exactly that set, in 4 of 4 runs.
  - Ternary networks pushed toward a random set that neither format grows (as many frequencies as float32's set on that split, none shared with either) ended on it: exactly in seed 0 (three frequencies) and with 4 of 5 and nothing else in seed 1. In every split we tried, every final frequency came from the pushed set.
- The same push on a ternary network that had already formed its set did nothing (4 of 4 unchanged).
- So the format is one way to decide the set in that early window, and an outside push is another, strong enough to override it. In these runs a formed set resisted both the push and the mild noise of Section 1 (noise up to .05 of the weights' scale, below the level that melts it).
- **Lost bets.** We also tried to hold two sets in one network, one for its float32 forward pass and one for its ternary pass. No network did. That bet and nine others lost in this run.

*Bound: 4 networks per arm. The run's 34 bets scored Brier .234, close to always saying 50 %. The 4-of-4 results are stronger than our forecasts of them.*

### D. Off the toy (Dec 10)
We ran four probes away from mod-97 addition. Taken together they are suggestive and mixed, and we lost more bets here than anywhere.

- **Two other small tasks** (2-layer, width-64 networks, 12 inits each):
  - *Induction*: a copy task with a random period between 12 and 32 tokens (a fixed period can be solved by a positional head).
  - *Sleuth*: classify which of 8 directions a faint object moves in, or "none", in real NASA TESS telescope image patches.
  - We compared which hidden units each network specialises, using unit-set Jaccard against float32. absmax formats stay close (.86 induction, .96 sleuth), mean|w|-clipped formats move away (.13 / .09) and sit nearer each other (.43 / .35).
  - With formats paired so that their mean rounding errors were about equal, clipping moved the units further than coarseness did. int4 absmax scored .53 / .55 against int8 clipped at .40 / .28, and int3 absmax .31 / .28 against a mean-clipped grid at .13 / .09 (paired sign-flip tests over the 12 inits, p ≤ .002).
  - A third task, the sum mod 3 of 8 ternary digits, has no "set" at all: two float32 runs that differ only in data order disagree.
  - **Lost bets.** A tiny init kick (0.1 %) kept float32's units better (.98 / .99) than int8 absmax did (.86 / .96), so "absmax keeps float32" is really "absmax barely perturbs it". Five other bets failed, and absmax ternary never learned induction (0 of 12).
  - *Bound: these readouts are unit indices, not frequency sets.*
- **A small language model** (WikiText-103; 2-layer attention-only for induction heads; a 4-layer model with MLPs for the residual directions):
  - Which head becomes the induction head looks like a symmetry-breaking choice that almost anything tips: unclipped int8 moved it in 4 of 4 inits and a plain data reshuffle in 2 of 4, and ternary formed no induction head at all in 8 runs. We can't attribute head identity to the format, and the two bets that said we could were lost.
  - Many layers read and write a few residual-stream directions, which we call a "rail". The format may choose where that rail sits. Over 16 inits its overlap with float32's rail location was absmax .71, float32 with data reordered .35, and ternary .17 (permutation test, absmax vs ternary, p .00005). On a larger 8-layer, 25M-parameter model the numbers were .80 / .47 / .08.
  - The step-0 predictor from A did not transfer: on this model it read the rail's location at chance (AUC .50 in float32), and all three preregistered bars failed. So did three steering bets.
  - *Bound: one dataset; the rail itself is a weak signal (its strongest score was about 2.6 standard deviations above chance, and 1.6 on the larger model).*
- **Composite moduli** (4 inits per format, split 0):
  - Every composite modulus showed sets: int8 vs float32 overlapped at .70-.95, ternary vs float32 at .21-.39, and a swapped split at ≤ .18.
  - Ambi bet .82 that composite moduli would behave like parity, which forms no set, and form no consistent frequency set either (the lab scored his words at .824). Surprisingly, they didn't (Brier .68). Parity's lack of a set looks like having a single key plus minibatch order, not like having a non-prime modulus.
  - Of the run's 12 bets, 3 lost. Besides Ambi's .82 bet: we gave 70 % to "the prime control 61 forms sets", and only 3 of its 8 networks learned (though the learned ones still split absmax from clipped); and we gave 55 % to "clipping moves the set within frequency classes", meaning frequencies related through the modulus's divisors, which also lost.
- **Networks that read networks**:
  - One small "reader" network design, with 16 learned filters, reads which frequencies are in another network's embedding. Averaged over 4 reader seeds, its filters agreed with those of a reader trained on float32 networks at int8 absmax .95, data reordered .59, int8 mean-clipped .14, ternary .08, and different init .03.
  - **Lost bets.** The filters were not the single-frequency detectors we predicted (only 8 % have one dominant frequency), another bet missed narrowly, and four bets were voided because clipped networks mostly failed to learn the reading task at all.
  - *Bound: toy meta-tasks; 21 bets, Brier .193.*

---

## Corrections and review history

*Written before publication, kept here for readers who want it.* An independent reader (Claude Sonnet 5.5, a different model from the one that wrote the analysis) re-checked every Lab-notes claim against the private receipts on 2026-12-13, and we corrected what it found. QUIRE (OpenAI Codex) read the repo and this article cold (first verdict 2026-12-15, final bytes confirmed 2026-12-18). The repo's [commit history](https://github.com/dd-dent/quant-frequency-sets/commits/main) records the fixes.

## Notes

¹ Dated 2026-12-13. One of the Claude seats coined "blood type"; the earliest use in the lab's records is a Claude-written preregistration of 2026-12-05, and we cannot say which seat. It stuck because once a network has learned, it mostly keeps its set (Figure 4 and the 36,000-step runs in Section 2 show how much it can still narrow).

² torch's random numbers can depend on the code path the processor takes, so the command loads each seed's init from `inits/`. Even from the same init, a machine from a different processor family changed 3 of 12 sets in our reruns, each by one frequency. Two machines with the same processor gave bit-identical runs. We have checked the int8-matches, ternary-mostly-doesn't pattern on two processor families, each time against a float32 twin from the same machine.

³ Receipts: [`receipts/sets_n4.json`](receipts/sets_n4.json) holds the 4-seed sets. The noise run and the review notes are in our private lab notebook.

⁴ Review: an independent reader, Claude Sonnet 5.5 (a different model from the one that wrote the analysis), re-derived every number in this section from the raw logs and checked the analysis against the preregistration. Its verdict was pass with fixes, and the fixes (mostly wording) are applied here. Its review is [`receipts/review_more_n.md`](receipts/review_more_n.md).

⁵ Receipts: [`receipts/more_n.json`](receipts/more_n.json) (all 136 networks, with machine and steps), [`receipts/logs.json`](receipts/logs.json), [`table.py`](table.py), [`analysis/score.py`](analysis/score.py), [`analysis/cutoffs.py`](analysis/cutoffs.py), [`analysis/figures.py`](analysis/figures.py).

⁶ Receipts: [`analysis/established_measures.py`](analysis/established_measures.py), with its output in [`receipts/established_measures.txt`](receipts/established_measures.txt). It reads the checkpoints, which are not shipped (1.5 GB); a rerun writes them.
