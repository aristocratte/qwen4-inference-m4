# Speed plan: over 50 tok/s, and much faster prompt reading, with apps open

The goal: writing above 50 tok/s and prompt reading well above today's ~350 tok/s on the MacBook Pro M4 16 GB, while
Claude and DeepSeek Harness stay open. This page says where the time goes today, then the levers from cheapest to
deepest, each with the code it takes and how it will be measured. Nothing here is measured yet unless it says so.

## Where the time goes

A real DeepSeek Harness session on 8 Dec (11 requests, UD-IQ2_XXS, the tuned engine, 10.5 GB cap, 128K context),
watched through Splash's `/status` without sending it anything:

| | Measured |
|---|---|
| Writing | 43.1 tok/s at 26K tokens of context, 30.5 to 35.8 tok/s past 60K |
| Reading new tokens | 276 to 356 tok/s (13,366 new tokens: 48 s before the first token) |
| Routed experts in memory | 4.8 GB, about 50 % of them (61 % on an idle Mac) |
| Experts a written token needs, found in memory | 95.2 to 95.4 % (98 % on an idle Mac) |
| Experts found in memory while reading a prompt | 50 % |
| Weights read from the SSD | 1.06 GB/s on average for 16 minutes, about 36 MB per written token |
| Prompt-cache pages reloaded from the SSD | 528 over 8 requests, 26 s in all |
| macOS | memory pressure at warning, 1.4 GB available, 2.4 GB compressed, 3.3 GB of swap; thermal state "fair" from the fourth minute to the end |

Three things follow.

- **Writing is bound by expert reads.** A verify cycle takes about 69 ms for about 3 tokens. With 4.7 % of the
  needed experts missing, an estimated 30 ms of it waits for the SSD. Each point of hit rate is worth about 5 ms per
  cycle: at 98 % (an idle Mac) the cycle would be near 50 ms, about 55 tok/s. The speed swings with the draft's
  acceptance (2.5 to 4.0 tokens a cycle, which depends on how predictable the text is) and with those stalls; the
  GPU's waves are prompt reading at full load, writing waiting on the SSD, and idle gaps while the agent runs tools.
- **Reading is bound by expert reads too.** Prompts are read 4,096 tokens at a time, and the tuned engine
  (`kPrefillGroupChunks = 1`) loads the missing half of the experts again for every chunk. Homebrew's engine loads
  them once per 4 chunks, at the cost of 400 MiB of buffers taken from the experts.
- **The root is memory.** Splash grows its expert store only while macOS keeps 1.7 GB available and 2.1 GB spare
  (`MemoryGovernor`). With Claude and DeepSeek open that never happens, so the store stays at its starting size and
  the prompt-cache pages are dropped to the SSD between requests. The heat adds to it: "fair" throttles the GPU.

## Levers

### 1. Settings, no code

| Lever | Expected | Cost |
|---|---|---|
| `CTX=65536` | KV memory 695 → about 350 MiB, given to experts and to the prompt cache | Sessions past 64K keep their older KV on the SSD |
| One DeepSeek surface, not two | DeepSeek Desktop or `qwen4 dsh` in the browser, not both: a few hundred MB | None |
| Claude Code in a terminal instead of the desktop app | Several hundred MB | Habit |
| `MAX_MEMORY=auto` when nothing else runs | 53 to 54 tok/s measured on an idle Mac | Memory pressure at warning at times |
| Raise the back of the Mac, keep it on AC | Delays "fair" | None |

### 2. The agent side: fewer tokens to read

DeepSeek Harness's `read` tool returns up to 51,200 bytes (about 13,000 tokens) a call, and other results up to
12,500 tokens before spilling to a file (`dsh-spill-policy`). At ~350 tok/s that is 35 s of reading per call.
Capping both near 4,000 tokens in the `qwen4` profile (`clients/clients.py`: the `spill-policy` row's
`maxInlineTokens`, and `readMaxBytes` of the `tool-fs` row inside the `preset-standard` agent preset) cuts the wait of
a large result by 3 to 4 times; the agent pages through big files with `offset`/`limit`, and the full output stays in
the spill file. Open point: a profile patch replaces a row's whole config, so changing a row inside a preset needs
the preset's patch syntax for child rows, not a copy of the whole preset. The same check settles whether the preset's
own `persona` row keeps the method that `qwen4.patch.yml` adds as `personaSuffix`. To measure: the
same task with both settings, tokens read and wall time per session, and the task's result.

### 3. The engine

**A. Prompt grouping, measured under pressure.** `GROUP=2` or `GROUP=4 install/splash-build.sh` builds variants of
the tuned engine into `splash-tuned-g2` and `splash-tuned-g4` (done). Grouping divides the expert reads of a long
prompt by 2 or 4 and takes 200 or 400 MiB from the experts. On an idle Mac the difference was within noise (443
against 452 tok/s); with half the experts missing it should be large. To measure: the three engines on a fresh
16,000-token prompt and on writing at 40K context, apps open.

**B. Lend the prompt buffers to the experts while writing.** The prompt buffers (`PrefillArena`, one 844 MiB
Metal buffer allocated once in `runtime/model/RuntimeArenas.hpp`) sit idle whenever the model writes, which is most
of an agent session. The expert store already grows and shrinks by chunks of about 1 GiB (`ExpertStore`:
`releaseAboveFloor`, `growTowardCap`) under the memory governor. The change: allocate the prefill arena through a
governor claim at the start of a prompt and release it when the prompt is read, so the store takes the memory back
for writing. Expected: about 0.8 GB more experts while writing, from 50 % to about 59 % resident, hit rate close to
the idle Mac's, writing near 50 tok/s with apps open; and since the buffers become temporary, the prompt can be read
in groups of 4 at no lasting cost, for both gains at once. Costs: an elastic chunk is released before each prompt and
refills from the SSD after it; allocating a Metal buffer of this size takes time; a change to maintain against each
Splash release. Code: `PrefillArena` construction moves from the runtime's start to `Qwen4ExpTarget`'s prefill
entry, behind a `MemoryGovernor` claim of class prefill; the arena's views are rebuilt per allocation. To raise
upstream with the measurements of A.

**C. Stream the token embeddings.** `token_embd` (273 MiB, IQ4_NL) is read one row per token, like the n-gram table
Splash already streams from the SSD with a row cache. Streaming it would give 273 MiB to the experts.

**D. Upstream the two constants.** `kPrefillGroupChunks` and the working-set margin as server options
([incoai/splash#1033](https://github.com/incoai/splash/issues/1033)), so none of this needs a rebuilt engine.

### 4. Hardware and macOS

- **Memory is the wall.** Every lever above moves memory toward the experts. A 24 GB Mac would hold nearly all of
  UD-IQ2_XXS's experts (an estimate).
- **Heat.** The GPU at full load for minutes puts the M4 in "fair". The live view now shows it (a WARM or HOT pill),
  with the experts' hit rate and the SSD's read rate, so a slow stretch can be read on the spot.
- **The SSD** reads at 3.4 GB/s with Splash's 32 parallel readers; the engine already uses it well. Never an external
  disk: half the speed.
- **Power.** On AC, Low Power Mode off; `pmset` offers no High Power mode on this M4.

## Measurement plan

When the Mac is free for an hour, with Claude and DeepSeek Harness open as in daily use, through `research/bench.sh`
under the memory watchdog, one model at a time:

1. Baseline: the tuned engine, 10.5 GB cap, 128K. Writing at short and at 40K context, a fresh 16,000-token prompt.
2. `CTX=65536`, same measures.
3. `splash-tuned-g2` and `splash-tuned-g4`, same measures.
4. The best of 1 to 3 on the 28 checked tasks: no option that loses tasks is kept.
5. If B is built: same measures, plus a 30-minute agent session.

Done when writing stays above 50 tok/s at 40K context and reading above 500 tok/s on a fresh prompt, apps open,
with the same task scores.
