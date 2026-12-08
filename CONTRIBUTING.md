# Contributing

Measurements from other Macs are the most useful contribution: this repo was tuned on one MacBook Pro M4 with 16 GB.

## Reporting a measurement

Open an issue with:

- the Mac (chip, GPU cores, RAM), macOS version, free disk, and whether other apps were open;
- the quant (`./qwen4 model`), Splash version (`brew list --versions splash`), tuned engine or not;
- the settings you changed (`MAX_MEMORY`, `CTX`, `EFFORT`, `LOOP`);
- what the live view of `./qwen4 serve` showed: writing and reading speed, free memory, pressure, swap. For a
  repeatable number, `research/bench.sh` runs the protocol in [docs/results.md](docs/results.md).

Writing speed moves by about ±3 tok/s from one generation to the next (the draft's acceptance varies): compare
several runs, not one.

## Changing the code

- Test without loading a model. `serve/try-fake.sh` runs `qwen4 serve` and its view against a fake engine in a
  temporary folder; `./qwen4 install --dry-run` walks the installer without changing anything; `./qwen4 clients`
  only reads. When a change needs the real model, say how you checked memory before and during the run.
- Keep the memory watchdog on for real runs, and one model at a time. A 16 GB Mac can freeze while this model loads.
- An option that makes the model worse is rejected even if it is faster: check quality with `research/quality.py`
  (temperature 0, fixed seed, answers checked by programs), not only speed.
- Bash and Python from the standard library, Python 3.9 or later (macOS's own `python3`), no new dependency for
  `install/`, `serve/` or `clients/`. Scripts say in their header what they do and how to run them.
- The figures in `docs/charts/` (light and dark PNG) are drawn by `python3 -I docs/charts/charts.py` from the
  numbers in `docs/results.md`: change both together.
- Model files never go in the repo. A new quant goes in `install/models.py` with its pinned revision, size and
  SHA-256, and a measurement.
