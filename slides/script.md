# Talk script

About 1,600 words, about 12 minutes at 130 words per minute. That leaves about 3 minutes for questions in a 15-minute slot. Slide numbers match `slides.pdf`.

## 1. Title

Hi, I'm Arya. My project replicates two papers from our reading list on a real Python backend. The first paper is TOGLL, which uses an LLM to write test oracles. The second is Cheng et al., which compares test-case prioritization techniques.

## 2. The project

This is a replication with adaptation. I take the evaluation from each paper and run it on a new subject program.

The subject is Stormcloud. It is a Python research backend that I own. It has about 1,560 pytest tests, and CI runs them on every pull request.

For TOGLL, the question is: can an LLM write the checks in a test? For Cheng et al., the question is: which test order finds failures first?

Everything in the repo re-runs with `make all`. Every number on these slides is read from the results files. I did not type any of them by hand.

## 3. Paper 1: TOGLL

A unit test has two parts. The prefix sets things up and calls the code. The oracle is the check: an assert, or an expected exception.

TOGLL fine-tunes a small code model, 110 million parameters, to write the oracle. Its input is the prefix, the method body and the Javadoc.

The paper scores oracles in two ways. Correctness: does the oracle pass on correct code? If it fails, it is a false positive. Strength: how many mutants does it kill? A mutant is a copy of the code with one small change.

On 25 Java projects, TOGLL's oracles kill 83 percent of what EvoSuite's oracles kill. They also kill 1,023 mutants that EvoSuite misses. About 25 percent of its assertions are false positives.

## 4. My setup

I asked the same question on my own code.

I took 4 Stormcloud modules and my own tests for them. That is 19 test functions with 69 oracles.

First, I strip every oracle with an AST transformer. Then Claude Haiku gets the module source and the stripped test file, and writes the oracles back. This is zero-shot. There is no fine-tuning. The input is close to TOGLL's prompt P5, which is the prefix plus the full method body.

Then I run the generated tests on the correct code. Any test that fails is a false positive, and I remove it. TOGLL does the same before it measures strength.

Last, I make 266 mutants. Each one changes one place in the code. Every set of oracles runs on the same list of mutants.

One difference to keep in mind: my baseline is my own hand-written oracles. TOGLL's baseline is EvoSuite.

## 5. Stripping

Here is what the model sees. On the left, the top is my real test. It calls `scrub_text` and checks that the API key is gone. Below it is the prefix. The assert is now `_ = out`. The expected value is gone.

The rules are on the right. Each rule has a unit test. An assert with a comparison keeps only the part that runs the code. A `pytest.raises` block becomes a try and except, with no exception type, so the model does not see which exception to expect. Assert messages are dropped, because they can contain the answer.

There is one more test. The model's reply must call the module exactly as the prefix does: same functions, same number of calls. So the LLM can only add checks. It cannot add new test inputs. Without this test, the comparison would not be fair.

## 6. TOGLL result

This chart shows the percentage of mutants killed in each module, for four sets of oracles.

With no oracles, only crashes kill mutants. That is 70 of 266, or 26 percent. My oracles kill 167, or 63 percent. The filtered LLM oracles kill 176, or 66 percent. Together they kill 178.

So, on these 4 modules, zero-shot LLM oracles killed slightly more mutants than mine. The LLM was better on three modules. On `nlp`, mine were slightly better.

## 7. What the LLM caught, and what it got wrong

On the left is an example of what the LLM caught. My test checked only that the API key was gone from the output. The LLM's test compared the full output string, including the marker that replaces the secret. So if a mutant changes the marker, the LLM's test fails and mine does not. In total, the LLM killed 11 mutants that mine missed. Mine killed 2 that the LLM missed.

On the right is what it got wrong. One of the 19 generated test functions failed on correct code. It is in the `nlp` module. The model traced a tokenizer in its head. It expected the string "12", but the code returns "12" with a comma.

This one test matters a lot. A test that fails on the correct code also fails on every mutant. So without the filter, the LLM set "kills" 182 mutants, and that number is not valid. The filter is necessary. That is the same reason TOGLL removes false positives before it measures strength.

## 8. Paper 2: Cheng et al.

The second paper is "Revisiting Test-Case Prioritization on Long-Running Test Suites," from ISSTA 2024.

Test-case prioritization means changing the order of tests so that failures show up early. The paper uses 10 Java projects whose CI suites take 6.5 hours on average. It scores 59 techniques with APFDc. APFDc measures how early the failures come, in wall-clock time. A score of 1 means all failing tests run first. Random order gives about 0.5.

I test four of their findings. Random order scores 0.50. IR TF-IDF, which matches the words in the git diff to the words in each test file, scores 0.65. Finding F9: if you divide a technique's score by the test's run time, the result improves. Finding F10: hybrids of run time and failure history do best.

## 9. My setup: making faults from PR history

Stormcloud has no record of CI failures, so I had to make faults.

For a merged pull request, there is a base commit B and a head commit H. I run the full suite twice: once on H, and once on B's source code with H's tests. A test that passes on H and fails on B detects the change in that PR. I call it fault-revealing.

65 merged PRs changed both source and tests. I picked 20 at random with seed 7. The runs went in PR order, and I stopped after the oldest 8. So these are the oldest 8 of a random 20, not a random 8.

Each run uses a new Postgres container and a 60-second limit per test.

I score six orders: the current file order, random, changed test files first, IR TF-IDF, IR divided by run time, and past failures plus IR.

## 10. Publishing the data without the source

The raw data holds Stormcloud's diffs and test files, and those are private. But the course needs a public repo that reproduces the results.

IR TF-IDF only asks one question about two tokens: are they the same? So I replace every token with a keyed hash and delete the text. The key is not kept, so nobody can reverse the hashes with a word list.

Two tests pin this. A property test checks that hashed tokens and plain tokens give the same TF-IDF scores. A golden test checks that the published results are exactly what the published data gives. I also compared the public data with the private run, and all 8 PRs got the same APFDc.

## 11. Prioritization result

The bars are the mean APFDc over the 8 PRs. The dots are the single PRs.

Random scores 0.50, which is what it should be. The current file order scores 0.60. IR TF-IDF scores 0.66. The dashed line is Cheng et al.'s value for the same technique, 0.65.

Changed test files first scores 0.87. IR divided by run time scores 0.96, and it beats random on all 8 PRs.

PR 267 is an outlier. It has 361 fault-revealing tests. If I remove it, no mean changes by more than 0.02.

## 12. What reproduced

This table puts the two papers next to my results.

For TOGLL: the LLM oracles killed 105 percent of what my oracles killed. TOGLL killed 83 percent of what EvoSuite killed. The direction is different, but the baseline is also different, so I mark it as partly reproduced. Each set of oracles killed mutants the other missed. That did reproduce. False positives: I count test functions, the paper counts assertions, so I mark it as partly reproduced. I did not run fine-tuning, the prompt study or Defects4J.

For Cheng et al.: random is 0.50 in both. IR TF-IDF is 0.65 in the paper and 0.66 here. Dividing by run time improved IR, as in their F9. I could not test F10, because 8 PRs are not enough failure history.

## 13. Limits

There are five limits.

First, my TOGLL baseline is my own tests. EvoSuite records the values the code actually returns, so it is a stronger baseline.

Second, the LLM reads the code. If the code has a bug, the oracle can copy the bug. My mutants are made after the oracles, so this experiment does not measure that risk.

Third, how I define faults. 84 percent of fault-revealing tests are in test files that the PR changed. That helps "changed files first" and IR.

Fourth, suite size. My suite takes a median of about 10 seconds. Cheng et al.'s suites take 6.5 hours. A better order saves seconds here, not hours.

Fifth, the sample is small: 8 PRs, 4 modules, and one person labeled the results.

## 14. Summary

To sum up: zero-shot LLM oracles killed 176 of 266 mutants, and mine killed 167. One of 19 generated tests was wrong, and the filter caught it.

For prioritization, random order and IR TF-IDF gave the same APFDc as Cheng et al. Dividing by run time gave the largest gain, as in their finding F9.

The make targets on the slide re-run each part. Thank you. I'm happy to take questions.
