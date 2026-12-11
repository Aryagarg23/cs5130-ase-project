# LLM Test Oracles and Test-Case Prioritization on a Real Python Backend

CS 5130 Advanced Software Engineering (University of Cincinnati), course project by Arya Garg.

This is a **replication with adaptation** of two papers from the class reading list. I run their evaluations on a new subject program, Stormcloud, a Python research backend that I own.

1. **TOGLL** (Hossain and Dwyer, ICSE 2025). Can an LLM write the oracle (the checks) of a unit test? I strip the oracles from my own tests, let a local LLM (Qwen4-35B-A3B on my own GPU) write them back, and compare mutation scores. The question for both papers: do the Java results carry over to Python?
2. **Revisiting Test-Case Prioritization on Long-Running Test Suites** (Cheng et al., ISSTA 2024). Which test order finds failures first? I make faults from 8 merged pull requests and score 6 orders with APFDc.

- Report (3 pages): [`report/report.pdf`](report/report.pdf)
- Slides: [`slides/slides.pdf`](slides/slides.pdf)
- Video (about 20 minutes): [`video/presentation.mp4`](video/presentation.mp4)

## Setup

Python 3.12 and, for the PDFs, [tectonic](https://tectonic-typesetting.github.io/).

```bash
make venv
```

This makes `.venv/` and installs the pinned packages in `requirements.txt` (pytest, pydantic, hypothesis, matplotlib).

## Run

| Command | What it does | Time |
|---|---|---|
| `make test` | 57 unit and property tests (`ase/tests/`, `subjects/tests/`) | about 5 s |
| `make togll` | TOGLL experiment: strip oracles, run 266 mutants against 4 oracle sets, write `results/togll.json` | about 15 s |
| `make rtp` | Prioritization experiment: score 6 orders on the 8 PRs in `data/prioritization/`, write `results/rtp.json` | about 5 s |
| `make figures` | Write `report/numbers.tex` and `report/figs/*.pdf` from `results/*.json` | about 3 s |
| `make report` | Build `report/report.pdf` | |
| `make slides` | Build `slides/slides.pdf` | |
| `make all` | All of the above, in that order | |

Every number in the report and the slides comes from `results/*.json` through `report/numbers.tex`. No number is typed by hand.

## Layout

```
ase/
  togll.py        TOGLL replication: strip oracles, generate, filter, mutate, score
  mutate.py       first-order AST mutator (8 operators)
  collect.py      builds the PR dataset (needs the private Stormcloud repo, see below)
  redact.py       replaces source text with keyed token hashes for publication
  rtp.py          prioritization orders and APFDc scoring
  metrics.py      APFD, APFDc, time to first failure
  figures.py      report/slide figures and numbers.tex
  tests/          unit and property tests for all of the above
subjects/
  stormcloud/     4 Stormcloud modules: log_scrub, nlp, tagging_input, evidence
  tests/          my original tests for those modules (the TOGLL baseline)
togll_generated/  prompts, stripped prefixes, the model's replies (raw_llm_*.json), filtered replies
data/prioritization/
  pr_*.json       8 PRs: per-test results on head and base, hashed tokens
  sample.json     the random sample (65 eligible PRs, seed 7, 20 picked)
results/          togll.json, rtp.json
report/           report.tex, numbers.tex, tab_ops.tex, tab_prs.tex, figs/ (all but report.tex generated)
slides/           slides.tex, diagrams.tex (TikZ pipeline diagrams)
video/            presentation.mp4
```

## Which experiments were reproduced

| Result in the paper | Paper | This project | Reproduced? |
|---|---|---|---|
| TOGLL: kills by LLM oracles vs. baseline oracles | 83% of EvoSuite's | 95% of my oracles' (159/167) | Yes in direction; the baseline differs |
| TOGLL: each set kills mutants the other misses | 1,023 and 3,690 | 10 and 2 | Yes |
| TOGLL: false positives on correct code | 25% of assertions | 2 of 19 test functions | Partly: the unit differs |
| TOGLL: fine-tuning, prompt study (RQ1), Defects4J (RQ5) | | not run | No |
| Cheng et al.: random order APFDc | 0.50 | 0.50 | Yes |
| Cheng et al.: IR TF-IDF on the git diff, APFDc | 0.65 | 0.66 | Yes |
| Cheng et al. F9: a cost-cognizant hybrid improves a basic technique | improves | 0.66 to 0.96 | Yes |
| Cheng et al. F10: time + history hybrids are best | best | 8 PRs are too little history | No |

The report's Section 3 gives the differences and limits.

## What re-runs from this repo, and what does not

**Re-runs from this repo alone:**

- All unit and property tests.
- The full TOGLL mutation experiment. `make togll` strips the oracles again, uses the cached model replies in `togll_generated/test_llm_*.py`, runs the correctness filter, makes the 266 mutants and scores all 4 oracle sets. The output matches the original run exactly.
- The full prioritization scoring. `make rtp` reads the published PR data and computes every order and APFDc. A test (`test_published_results_match_published_data`) checks that `results/rtp.json` is exactly what this data gives.
- All figures, the report and the slides.

**Needs the private Stormcloud repository:**

- `ase/collect.py`, which runs the full Stormcloud suite on the head and base of each PR (a new Postgres container per run, a 60 s limit per test). It runs from inside a Stormcloud checkout with `STORMCLOUD_TEST_DATABASE_URL` set. Its output has Stormcloud's source diffs and test files, so it is not published. `ase/redact.py` turns that output into `data/prioritization/`.
- New LLM replies. These need the model server (next section). `ase/togll.py` calls it only when `togll_generated/test_llm_<module>.py` is missing.

## How the LLM oracles were made

The prompts are `togll_generated/prompt_<module>.md`. Each prompt holds the module source and the stripped test file, and asks for the same file with oracles added. This is close to TOGLL's prompt P5 (prefix plus the full method body). There is no fine-tuning.

The model is Qwen4-35B-A3B (a mixture-of-experts model with about 3B active parameters), as a 4-bit GGUF build (`SC117/Qwen4-35B-A3B-abliterated-UD-GGUF`, UD-IQ4_XS). It runs in llama.cpp (server build `b13186-d3178706c`) behind an OpenAI-compatible API on one RTX 3090 Ti. The call uses temperature 0, seed 0 and a 16,384-token limit. One reply per module, no retries, no hand edits.

`togll_generated/raw_llm_<module>.json` records the model id, server build, settings, token counts and the full reply. Two tests guard the replies:

- `test_cached_replies_are_the_local_models_unedited_output` checks that each `test_llm_*.py` is exactly the code in the recorded reply, from the recorded model and settings.
- `test_generated_oracles_call_the_code_under_test_exactly_as_the_prefix_does` checks that each reply calls the module exactly as the prefix does, so the LLM added checks and did not add test inputs.

With greedy decoding the replies repeat: I asked again for `log_scrub` and `tagging_input` and got byte-identical replies. To make new replies, start any OpenAI-compatible server, delete `togll_generated/test_llm_*.py`, and run:

```bash
ASE_LLM_URL=http://127.0.0.1:8000/v1 ASE_LLM_MODEL=qwen4-35b-a3b-abliterated make togll
```

A different model or server build can give different replies.

An earlier version of this repo (commit `5906e6f`) used Claude Haiku for the replies. Haiku's oracles killed 176 mutants (105% of mine). I replaced it with the local model so that every step runs on my own hardware and the replies can be regenerated exactly.

## How the prioritization data was made public

The raw data holds Stormcloud's source diffs and test files, which are private. The IR TF-IDF order only needs to know whether two tokens are equal. So `ase/redact.py` replaces every token with the first 12 hex characters of an HMAC-SHA256 hash and deletes the text. The key was random and was not kept.

- `test_hashing_tokens_keeps_tfidf_scores` (a Hypothesis property test) checks that hashed and plain tokens give the same TF-IDF scores.
- Before publishing, I compared the redacted data with the private run. The APFDc and time to first failure of every order were identical for all 8 PRs.

The published files still hold test IDs and names, file paths, test times, pass/fail results, PR numbers, merge commit subjects (with branch names) and commit SHAs.

## Papers

- S. B. Hossain and M. B. Dwyer. *TOGLL: Correct and Strong Test Oracle Generation with LLMs.* ICSE 2025.
- R. Cheng, R. Jabbarvand, et al. *Revisiting Test-Case Prioritization on Long-Running Test Suites.* ISSTA 2024.
- S. Elbaum, A. Malishevsky, and G. Rothermel. *Incorporating Varying Test Costs and Fault Severities into Test Case Prioritization.* ICSE 2001 (APFDc).
- Q. Peng, A. Shi, and L. Zhang. *Empirical Study of Data-Driven Test Case Prioritization.* ISSTA 2020 (IR TF-IDF).
