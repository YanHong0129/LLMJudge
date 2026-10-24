# Prompt version comparison: real improvement or noise?

A self-contained experiment: classify 30 synthetic customer-support emails into
`refund / technical / billing / other` with two prompt versions, 5 times each,
and check whether the difference between the versions is larger than the
difference between two runs of the same version.

- Start here: [`SUMMARY.md`](SUMMARY.md) - what was built, measured, inferred and not done
- Run 1, accuracy: [`RESULTS.md`](RESULTS.md)
- Run 2, first-token logprobs: [`RESULTS-logprobs.md`](RESULTS-logprobs.md)
- Why every choice was made: [`NOTES.md`](NOTES.md) (中文)

## Rerun it

Python 3.9+, standard library only. Nothing to install.

```bash
export OPENROUTER_API_KEY=...        # read from the environment only
python3 run.py full && python3 analyze.py                       # run 1
python3 run.py full --config config-logprobs.json \
  && python3 analyze.py logprobs/full                           # run 2
```

Other commands:

| command | what it does | cost |
|---|---|---|
| `python3 run.py estimate [--config ...]` | prices the full run from the provider's current prices | free |
| `python3 run.py pilot [--config ...]` | 3 cases x 1 repeat x 2 versions | ~$0.0002 |
| `python3 run.py full [--config ...]` | 30 cases x 5 repeats x 2 versions = 300 calls | ~$0.01 |
| `python3 run.py pilot --config config-logprobs.json --temperature 1.0` | the same pilot at another temperature, in its own folder | ~$0.0002 |
| `python3 analyze.py [folder]` | `results/<folder>/calls.jsonl` -> a report | free |
| `python3 analyze.py --compare logprobs/pilot logprobs/pilot-t1.0` | temperature check | free |
| `python3 -m unittest test_run test_labels test_margins test_analyze` | 71 offline tests | free |

`run.py` can be stopped and rerun: answered calls are skipped, failed calls are
retried. It refuses to continue into a results folder that was made with a
different config, prompt or case file, so two experiments never end up in one
table. To start over, move `results/full/` away.

## Files

| file | what it is |
|---|---|
| `cases.jsonl` | 30 emails with gold label, difficulty, and why that label is correct |
| `prompts/v1.txt`, `prompts/v2.txt` | the two prompts, sent verbatim; `prompts/README.md` explains the difference |
| `config.json` | run 1: model, pinned provider, temperature, max_tokens, repeats, order seed |
| `config-logprobs.json` | run 2: the same, plus `logprobs`, `top_logprobs` and its own results folder |
| `run.py` | makes the calls and records each one |
| `labels.py` | label parsing, the per-row logprob check, P(wrong) and margin - shared by recording and analysis |
| `analyze.py` | computes everything in the reports' Observations |
| `margins.py` | the logprob sections (O7-O9) and the temperature check |
| `interpretations.md`, `interpretations-logprobs.md` | hand-written Interpretations and limitations, pasted into the reports |
| `results/<pilot|full>/`, `results/logprobs/<...>/` | `setup.json` (exact settings), `pricing.json` (prices at run time), `calls.jsonl` (one line per call) |
| `results/logprobs/superseded-2026-10-23/` | the first logprob pilot, kept after the scoring was changed |

## What one call records

Raw output, strict and lenient parsed label, requested and served model,
served provider, every request parameter, start time, latency, retry log,
input / output / reasoning tokens, and the cost OpenRouter reported. A call
that fails after retries is written as an `api_error` row rather than dropped.
