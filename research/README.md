# Research bench

The scripts behind the measurements: how fast Qwen4-35B-A3B runs under Splash with each setting, how well it solves
tasks a program can check, how it works through them, what its weights say about its hesitations, and its
successful runs kept as training data.

## What it measures

`bench.sh` starts Splash with one configuration at a time and measures it.

- Speed (`MODE=speed`, the default): load time, first reply, writing and prompt reading speed, draft acceptance,
  lowest free RAM, wired memory, GPU memory, disk reads and swap. `bench.sh list` shows every Splash option;
  options combine with `+`, as in `defaut+ctx64k+verify-all`.
- Quality (`MODE=quality`, through `quality.py`): `SUITE` picks the tasks. `base` is short code and security
  questions, `codecyber` code and security tasks whose answers are run, `offensif` exploits and ARM64 reverse
  engineering against toy targets, `web` and `web-vague` exploitation of local, deliberately vulnerable web services
  run in a sandbox, `maths` problems drawn by seed, `sonde` a probe of when the model reasons and when it computes.
  The model works as an agent with a sandboxed Python session, or in the pi harness (`HARNESS=pi`).

Then, from the runs' files:

- `process.py`: how each try went, reasoning before the first call, calls, errors, loops, reasoning by kind of step.
- `hesitations.py`: hesitation markers and repeated paragraphs in the reasoning.
- `trajectories.py`: the successful agent tries as fine-tuning trajectories, in the agent's own format.
- `weights.py`: weight-space analysis of the GGUF without loading the model: SC117's refusal direction read back, a
  hesitation direction, and variants with that direction edited out.

`live.py` follows a running quality measurement; `background.sh` runs `bench.sh` detached from the calling shell;
`cell.sh` is one cell of the Dec. 7 plan.

## Run one measurement

Install first (`qwen4 install`). Data lives in `QWEN4_MODELS`, `~/models` by default: the model, the DFlash2 draft,
the rebuilt engine in `splash-tuned`, the tools venv in `venv-tools`, and run outputs in `bench`.

```bash
LONG_TEXT=~/src/llama.cpp/tools/server/README.md research/bench.sh defaut
MODE=quality SUITE=codecyber research/bench.sh defaut
python3 -I research/live.py
python3 -I research/process.py ~/models/bench/<run>/defaut.quality.jsonl
```

The long prompts are cut from `LONG_TEXT`; the published runs used llama.cpp 1.1.1's `tools/server/README.md`.
`python3 -I research/quality.py --self-test` checks every grader without a model.

## Safety

Loading this model can freeze a 16 GB Mac. `bench.sh` refuses to start when another model is running, when the port
is taken, or when free memory is low, and runs Splash under `serve/memguard.sh`, which kills it if the Mac stops
answering (`GUARD=strict` also on critical pressure, low free memory, wired memory or swap growth). Run one model
at a time.

## Results

Summaries of every run are in `results/bench`: `summary.tsv` for speed (no header; the columns are those
`bench.sh` prints), `quality.tsv` for quality. Files written before Dec. 8 have French headers and status words.

## Language

Prompts, system messages, worked examples and every note sent to the model are in French: the published results
were measured with them, so they are kept as they were. The field names of the JSONL answer logs are French too, so
that old and new runs read the same.
