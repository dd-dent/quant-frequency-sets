# Ternary weights change which Fourier frequencies a tiny transformer learns, and int8 weights mostly don't

*Authors: Ambi; Claude (Anthropic) instances; QUIRE (OpenAI Codex). Who did what: [CREDITS.md](CREDITS.md). Full write-up: [`ARTICLE.md`](ARTICLE.md), also [on Hugging Face](https://huggingface.co/blog/ambi-smiles/quant-frequency-sets).*

![int8 keeps float32's frequencies; ternary keeps little more than a fresh init would](figs/fig1_int8_vs_trit_n16.png)

*Each mark is one seed: how much of a float32 network's frequency set was kept by the same network trained in int8 (blue) or ternary (orange), from the same init on the same data. Grey: a float32 network from a different init. Every network learns the task (at least 99.8 % of all sums right).*

A one-layer transformer that learns addition mod 97 does it with a handful of Fourier frequencies (Nanda et al. 2023). We call that handful its **frequency set**: the frequencies k (1-48) whose amplitude in the network's outputs is at least 5 % of the largest one (`carve` in `common.py`).

![What a frequency set is](figs/fig0_what_a_set_is.png)

*Seed 0: each bar is how strongly a network uses one frequency. The tall ones, above the 5 % line, are its set.*

**Claim.** Train copies of the network from the same random init on the same data split, each with a different weight format. With int8 weights it mostly learns the same frequency set as with float32. With ternary weights (each weight in {−1, 0, +1} times a per-block scale, clipped at the block's mean |w|) it learns the task just as well, but keeps only a little more of float32's set than a float32 network started from a different init (.25 vs .15, higher in 10 of 16 seeds, sign test p ≈ .09). Random noise of ternary's rounding-error size, drawn fresh each step, moves the set about two-thirds as far (.48 of the set kept, against .21 for ternary on the same 8 seeds), so the size of the error alone doesn't account for it.

**Number.** Each quantized network is compared with its **twin**: a float32 network trained on the same machine from the same init and split. Overlap is Jaccard (shared frequencies ÷ frequencies in either set). Seeds 0-15, and the data split is always equal to the seed.

| network compared with the float32 twin | seeds | learned | overlap | exact twin set |
|---|---|---|---|---|
| int8 | 0-15 | 16/16 | **.84** | 8 of 16 |
| float32 + noise the size of int8's rounding error | 0-7 | 8/8 | .79 | 3 of 8 |
| float32 + noise the size of ternary's rounding error | 0-7 | 8/8 | .48 | 0 of 8 |
| ternary | 0-15 | 16/16 | **.25** (.21 on seeds 0-7) | 0 of 16* |
| float32 from a different init, same split | 0-15 | 16/16 | .15 | 0 of 16 |
| *float32 with a different seed and split* | 0-15, mean of 120 cross pairs | | *.06* | |

*Bound: one toy task, one architecture, 16 seeds. A set holds 2 to 6 frequencies, so one frequency moves an overlap by .5, or by .67 for the one 2-frequency set (ternary, seed 6). In the int8 and ternary rows, seeds 0-7 ran on AMD machines and seeds 8-15 on Intel; the noise and re-init rows ran on AMD (preregistered as controls after the first results). Every network shared a machine with its twin. \*Against the other processor family's float32 twin, ternary seed 15 matches exactly: twins from different families can differ by a frequency, about the size of the gap between the ternary and re-init rows. `python table.py`, run from the repo root, rebuilds every number in this table from `receipts/`.*


**Command.** From the repo root, with Python 3.12 or newer, install the pinned versions, then train seed 0 in three formats. Each `train.py` takes seed, data split and format, and runs on one CPU thread (about 25 minutes, three networks at once, on a machine with 3 free cores):

```
pip install -r requirements.txt
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RO_INIT=1
python train.py 0 0 fp32 &  python train.py 0 0 int8 &  python train.py 0 0 trit &  wait
python keys.py cells/fp32_s0_sp0 cells/int8_s0_sp0 cells/trit_s0_sp0
```

On Linux, plain pip installs the CUDA build of torch 2.15.0, several GB; that is what our machines ran. The CPU-only wheel (`--index-url https://download.pytorch.org/whl/cpu`) is much smaller, but we haven't checked that it gives bit-identical results.

With uv, `uv run reproduce.py` does the same in one step: it sets the thread pins and `RO_INIT` itself, from the locked `pyproject.toml`/`uv.lock`.

`RO_INIT=1` loads the seed's starting weights from `inits/`, because torch's CPU random numbers can differ between processors. If `inits/` is missing, `python make_inits.py` rebuilds it and checks every file against its hash. On our AMD EPYC machine `keys.py` printed:

```
cells/fp32_s0_sp0: frequencies [1, 10, 45]  test acc 1.000  all-pairs acc 1.000
cells/int8_s0_sp0: frequencies [1, 10, 45]  test acc 1.000  all-pairs acc 1.000
cells/trit_s0_sp0: frequencies [6, 10, 25]  test acc 1.000  all-pairs acc 1.000
overlap cells/fp32_s0_sp0 vs cells/int8_s0_sp0: 1.00
overlap cells/fp32_s0_sp0 vs cells/trit_s0_sp0: 0.20
overlap cells/int8_s0_sp0 vs cells/trit_s0_sp0: 0.20
```

**Compare with your own twin, not with our sets.** If you diff your `log.json` against `receipts/logs.json`, expect rows to differ on another processor family: on an Intel rerun of seed 0, 6 of 25 float32 rows and 9 of 25 int8 rows had a different set mid-training from our AMD receipt, while the final sets, the block above, matched exactly. Two machines with the same AMD processor gave bit-identical runs. Machines from different processor families (our Intel and AMD ones) drift apart in the low bits from step 2, and rerunning seeds 0-3 on a machine unlike the original changed 3 of 12 sets by one frequency each. We expect, on another machine, that your int8 network will mostly match your float32 network and your ternary network mostly won't. We have checked that on two processor families, each time against a float32 twin from the same machine, so compare each of your networks with its own twin.

## Every format (seeds 0-7)

![Every set, every seed](figs/fig2_sets_by_seed.png)

*One row per seed. A blue ring around a black square: int8 kept float32's frequency. Orange diamonds, just below, are ternary's set and mostly sit elsewhere.*

![Every format and control](figs/fig3_format_ladder.png)

*Further right = more of float32's set kept. Hatched = clipped at the block's mean |w|; grey = float32 controls.*

Coarser formats keep less of float32's set: int8 .86, int4 .62, MX-FP4 .61, ternary with absmax scaling (nothing clipped) .28, 1-bit .22, and ternary clipped at mean |w| .21 (the same format as the headline's .25, on these 8 seeds). Clipping matters too. Run long, so that both formats get the same training, int8 clipped at mean |w| (still 255 levels) keeps **.33** of float32's set and plain int8 keeps **.79**, each against a float32 twin at the same step, over 16 seeds.

## More

- **[ARTICLE.md](ARTICLE.md)** tells the whole story in the order we found it, including the claims that failed and the bets we lost.
- The frequency readout agrees with Nanda et al.'s embedding-based one: given the same number of frequencies, the embedding picks the same ones in 94 of 96 networks (`analysis/established_measures.py`).
- **What would sink the claim:** more seeds where ternary keeps the float32 set about as often as int8 does.

## Files

- `common.py`: the model, the frequency readout (`carve`) and the quantizers. `train.py`: one network. `keys.py`: print sets and overlaps.
- `noise.py`, `train_a3.py`: the matched-noise control (train.py plus two noise formats).
- `inits/`: the starting weights for seeds 0-15. `python make_inits.py` regenerates them and checks each against a stored hash; on some processors torch draws them differently, and the script says so. `receipts/`: every network's final set with each frequency's relative amplitude (`more_n.json`, controls in `controls.json`), its set every 500 steps (`logs.json`), the 4-seed sets (`sets_n4.json`), and the preregistration (`PREREG.md`, with its versions, hashes and a glossary of the lab names in it in `PREREG_VERSIONS.md`). `table.py` rebuilds the tables.
- `analysis/`: scoring, cutoff checks, a readout test on synthetic data, figures, and the established-measures check. Most of these read checkpoints, which aren't shipped (about 1.5 GB). A rerun writes them under `cells/`, laid out as `<machine>/cells/<format>_s<seed>_sp<split>/`.

Setup: AdamW (lr 1e-3 after a 10-step warmup, weight decay 1.0, betas .9/.98), full batch on a random 30 % of the 9,409 pairs, 12,000 steps, CPU, float32 activations. Weights are rounded to the format in blocks of 32 on every forward pass, with a straight-through gradient.
