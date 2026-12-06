# Talk script

About 1,930 words: about 13 minutes at a normal speaking pace (145 to 150 words per minute). That leaves about 2 minutes for questions in a 15-minute slot. The slide numbers match `slides.pdf` (24 slides).

## 1. Title

Hi, I'm Arya. Both papers I chose study Java. My question for this project is simple: do their results carry over to Python? I tested that on a real Python backend that I own.

## 2. The question

This is a replication with adaptation. I keep each paper's evaluation and change the language and the subject program.

The subject is Stormcloud, a Python research backend. Today it has about 1,560 pytest tests, and CI runs them on every pull request.

Paper one is TOGLL: can an LLM write the checks in a unit test? Paper two is Cheng et al.: which test order finds failures first?

Everything runs on my own machines, including the LLM. `make all` re-runs it, and every result number on these slides is generated from the results files.

## 3. TOGLL

A unit test has two parts. The prefix sets things up and calls the code. The oracle is the check: an assert or an expected exception.

TOGLL fine-tunes a small code model, CodeParrot with 110 million parameters, to write the oracle. Its input is the prefix, the method body and the Javadoc.

It scores correctness, meaning the oracle passes on correct code, and strength, meaning mutants killed. On 25 Java projects, TOGLL's oracles kill 83 percent of what EvoSuite's oracles kill, and kill 1,023 mutants that EvoSuite misses. About a quarter of its assertions are false positives.

## 4. What changes from Java to Python

Here is what is different in Python. Java has static types, so the method signature tells the model what comes back. In Python the model has to read the body. TOGLL gets a Javadoc for each method. My code has a few docstrings and mostly none. Java uses `assertEquals`. Python uses a bare `assert` on any expression, and truthiness matters, which comes back later. Expected exceptions are `pytest.raises` with an optional message match.

Also, my prefixes and baseline oracles are written by hand, not by EvoSuite, and my model is used zero-shot. So this tests whether the finding holds when the setting changes.

## 5. Why I did not fine-tune

I made that choice on purpose, for five reasons.

First, my question is transfer, not rebuilding TOGLL. I want to know if the finding holds with the tools a Python developer has today.

Second, there is no Python training set. TOGLL trains on tuples of prefix, method, Javadoc and oracle from SF110, which is 110 Java projects with EvoSuite tests. There is no Python version. I would have to build one first.

Third, my data is the test set. I have 19 test functions. Training on them would leak the answers.

Fourth, TOGLL's own ablation points away from training. Adding the method signature to the prompt raised accuracy by about 20 points. Changing the model size moved it by about 1 point. So I keep the context, the prefix plus the full module, and drop the training.

The cost is that I cannot reproduce their model and prompt study, RQ1.

## 6. TOGLL pipeline

This is the whole pipeline in `togll.py`. On the left, my test file goes through the strip step and becomes a prefix file. The prefix and the module source go to Qwen, running in llama.cpp on my GPU. Qwen returns a test file with oracles. The filter runs that file on the correct code and removes any test that fails.

In the middle, the mutator makes 266 mutants. At the bottom, four test files run against every mutant: the prefix alone, my tests, the filtered LLM tests, and both.

## 7. The 4 subject modules

I used four modules: `log_scrub`, which removes secrets from logs; `nlp`, which normalizes and tokenizes text; `tagging_input`, which rejects failed web captures; and `evidence`, which assembles evidence text. Together they have 19 test functions with 69 of my oracles, and 266 mutants.

They run without a database.

## 8. Step 1: stripping

Here is a real test. It calls `scrub_text` on a log line and checks that both secrets are gone and the host is still there. In the prefix, each assert becomes `_ = out`. The call stays. The expected values are gone.

The rules on the right each have a unit test. For a comparison, I keep the side that runs code and drop the expected value. Assert messages are dropped, because they can contain the answer. A `pytest.raises` block becomes a try and except on any exception, so the model does not see which exception I expected.

## 9. Step 2: generating with a local model

The model is Qwen4-35B-A3B. It is a mixture-of-experts model, so only about 3 billion parameters are active per token. It runs as a 4-bit build in llama.cpp on my RTX 3090 Ti. I call it with temperature 0 and seed 0. I ran two modules a second time and got byte-identical replies, so the result is repeatable.

The prompt has the full module source, the prefix file and three rules: do not change the tests or their calls, you may replace `_ = expr` with asserts, and reply with only the file.

One more test guards the comparison. Each reply must call the module exactly as the prefix does: same functions, same counts. So the LLM can only add checks, not new inputs. One reply per module, no retries, and I did not edit anything.

## 10. Steps 3 to 5

The filter removes any generated test function that fails on correct code, as TOGLL does.

The mutants are first-order: each changes one place in the code. There are 8 operators, such as emptying a string, flipping a comparison, or returning None.

A test file kills a mutant if any test in it fails. A timeout or a crash counts as a kill for every set. The whole run takes about 15 seconds on 8 workers.

## 11. TOGLL result

With no oracles, crashes alone kill 70 of 266 mutants. My oracles kill 167. Qwen's filtered oracles kill 159. Together they kill 169.

So Qwen's oracles kill 95 percent of what mine kill. TOGLL's kill 83 percent of what EvoSuite's kill. Same direction: the LLM is close to the baseline, but below it. Qwen was ahead on `log_scrub` and behind on the other three modules.

## 12. Kills by operator

Most mutants, 149 of 266, empty a string, and crashes catch only 26 of those. Most of the gap between my oracles and Qwen's is in that row: 88 against 82. The next slide shows why.

## 13. What each set caught

Qwen caught 2 mutants that I missed, both in `log_scrub`. Qwen compared the whole output string, so it caught a mutant that drops the redaction marker and one that keeps the wrong regex group. My test only checked that the secrets were gone.

My tests caught 10 that Qwen missed. Five are in `tagging_input`, where a mutant empties the rejection reason. This is a Python detail. I wrote `cleaned == '' and reason`. An empty string is falsy, so my assert fails. Qwen wrote `reason is not None`. An empty string is not None, so Qwen's assert passes. One more is in `evidence`: I matched the error message, and Qwen checked only the exception type. The last 4 are in `nlp`. Qwen did check those, but in the two functions the filter removed.

## 14. The false positives

Two of 19 generated test functions failed on correct code, both in `nlp`. One expected 1 segment, but the code returns 2: a paragraph and a sentence with the same span. The other expected the phrase "artificial intelligence" as a feature, and the code does not extract it. The model guessed what the code does. It did not run it.

Those two functions held 17 of Qwen's 72 oracles, so the filter removed a lot. And without the filter, those tests fail on every mutant, so Qwen would "kill" 168, which is not valid. The filter is necessary, as in TOGLL.

## 15. Paper 2: Cheng et al.

The second paper is about test-case prioritization: ordering tests so that failures show up early. It uses 10 Java projects whose CI suites take 6.5 hours on average, and scores 59 techniques with APFDc.

I test four findings. Random order scores 0.50. IR TF-IDF, which matches the words in the git diff to each test file, scores 0.65. F9: dividing a score by test time improves it. F10: hybrids of time and failure history do best.

## 16. Prioritization pipeline

Here is the pipeline. The top box is private and runs inside Stormcloud: run the suite on the head and the base of each pull request, and compare. The bottom row is public: hashed tokens, six orders, and APFDc against the fault-revealing tests.

## 17. Making faults

Stormcloud has no record of CI failures, so I make them. For a pull request with base B and head H, I check out both in git worktrees. I run the full suite on H. Then I copy H's tests onto B and run again: old code, new tests. A test that passes on H and fails on B detects the change. I call it fault-revealing. An import error on B counts as a failure.

Each run gets a new Postgres container, because old commits break on a newer schema. It runs on 8 workers, with a serial re-run when old tests break parallel collection, and a 60-second limit per test, because one pull request hung on a socket.

## 18. The sample

Sixty-five merged pull requests changed both source and tests. I picked 20 at random with seed 7, ran them in order, and stopped after the oldest 8. These are from September, so the suite then had 418 to 923 tests, not today's 1,560. I score only tests that pass on H. Pull request 267 is an outlier with 361 fault-revealing tests.

## 19. The orders and the metric

Each of the six orders uses only what CI knows before the run.

APFDc asks, for each failing test, how much of the suite's time is still left when it finishes, and averages that. Property tests check that it stays between 0 and 1, rises when a failing test moves earlier, and equals plain APFD when all times are equal.

## 20. Publishing the data

The raw data has private diffs and test files. But TF-IDF only asks whether two tokens are the same. So each token becomes a keyed HMAC hash, and the text is deleted. The key was random and was not kept.

A property test checks that hashed and plain tokens give the same scores. I also compared the public data with the private run: all 8 pull requests gave the same scores.

## 21. Prioritization result

Random scores 0.50 and the file order 0.60. IR TF-IDF scores 0.66; the dashed line is Cheng et al.'s 0.65. Changed files first scores 0.87. IR divided by time scores 0.96 and beats random on all 8. The median time to the first failure drops from 650 milliseconds to 2. Without pull request 267, no mean changes by more than 0.02.

## 22. Does it carry over?

TOGLL: the LLM oracles kill a little less than the baseline, 95 percent here and 83 percent in Java. Each set catches mutants the other misses. False positives appear, but I count functions, not assertions.

Cheng et al.: random and IR TF-IDF match. Dividing by time improves IR, as in F9. I could not test F10, because 8 pull requests are too little history.

## 23. Limits

The main limits: my TOGLL baseline is my own tests, and EvoSuite is stronger. The LLM reads the code, so it can copy a bug. It is one model with one reply per module. And my suite takes about 10 seconds, not 6.5 hours, so a better order saves seconds, not hours.

## 24. Summary

So, do the results carry over to Python? In direction, yes. A local model, used zero-shot, killed 95 percent of what my oracles killed, each set caught bugs the other missed, and the filter was necessary. For prioritization, random and IR TF-IDF match Cheng et al., and dividing by run time gave the largest gain, as in their F9.

Thank you. I'm happy to take questions.
