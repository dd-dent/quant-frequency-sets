# How to read `PREREG.md`

`PREREG.md` is shipped verbatim, as the authors' working note. It was frozen as a commit in a private repository before the first run. Each later addendum was appended, and frozen again, before its own run. Every earlier version is therefore a byte prefix of the shipped file, and you can check each hash yourself:

```
head -c 3430 receipts/PREREG.md | sha256sum    # base text
```

| version | bytes | sha256 | frozen (commit time, UTC) | first machine of that run started |
|---|---|---|---|---|
| base text: main run, 88 networks | 3430 | `2a1a5ed3ccd9e753d34a797c15a59757a45177f08ad2d3f9dda13bbad2d31e58` | 2026-12-12 16:24:21 | 2026-12-12 16:31:04 |
| + addendum A1: 36k float32 twins | 4011 | `a09e216a014da1a2e2d68f7022e3bf77fa7a5fd2f94e31ff8425732ea7ef802a` | 2026-12-12 19:17:55 | 2026-12-12 19:19:49 |
| + addendum A2: run-length control | 5381 | `607ee817ba8e1653c2f0507ef2ef1e972cb0a233a3d2eb864c1b04a338dc6ae7` | 2026-12-13 10:34:55 | 2026-12-13 10:37:01 |
| + addendum A3: re-init and matched noise | 7165 (whole file) | `a2798afd5f95e5d58feee8e23711e1fa2a4607bfad91cc13d07b5ea35e35a08f` | 2026-12-13 10:48:23 | 2026-12-13 10:50:35 |

The commit times come from a private repository, so you can't check them from outside.

**Names in the note.**
- **PITH** is the project's editor, who asked for the runs and reviewed the drafts. **SIEVE** is the lab seat (an AI agent) that designed and ran them.
- A **box** or **job** is one rented cloud machine (Hugging Face Jobs). Jobs a0-a7, c0, d0, e8-e14 and g0-g12 ran on AMD EPYC 7R13; b8-b15 ran on Intel Xeon 8375C.
- **hfjobs-kit/...** is the private storage path the machines loaded the code from. That code is this repository's `common.py`, `train.py`, `keys.py`, `noise.py`, `train_a3.py` and `inits/`.
- **"trip N" / "item N"** is item N of the editor's review notes.
- **`analysis/rule_oracles_2026-12-08/`**, **`KIT_SHA256SUMS`**, **`a3kit/`**, **RESULTS** and **tritiary 05fa963** are files and commits in the lab's private repositories and aren't shipped. The code they name is this repository's `common.py`, `train.py`, `noise.py` and `train_a3.py`, and `make_inits.py` checks the inits against their hashes.
- **`REVIEW_PR26.md`** is the independent review that ships, lightly edited, as `receipts/review_more_n.md` (its finding 2 is the clipping-versus-run-length point).
- **`sets.json`** is the scorer's output. Here it ships as `receipts/more_n.json`.
- The `{state:...}` and `[context:...]` lines are the lab's own notation for the register a note is written in. You can skip them.
