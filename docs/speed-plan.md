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

### Why the curves fall

Writing speed is the engine's verify cycles per second times the tokens each cycle keeps. Over the 2,061 requests
the bench logged from 6 to 8 Dec, mostly on an idle Mac:

| | Cycles per second, median | Writing, median |
|---|---|---|
| Context under 4K / past 32K (n = 22) | 14.0 / 13.3 | 46.7 / 45.0 tok/s |
| 2 to 5 min after loading / past 40 min | 13.5 / 14.2 | 49.8 / 40.8 tok/s |
| macOS thermal level 0 / 1 / 2 | | 47.3 / 45.1 / 46.4 tok/s |

- The engine itself holds its pace: neither context nor time nor heat moves its cycles much. What moves is the
  tokens per cycle, 3.7 on code and SQL answers against 2.8 to 2.9 on reasoning, so one session swings by a quarter
  as the text changes. Long sessions are mostly reasoning, hence the slow fall over time.
- With apps open the cycles slow down: 11 a second in the night test of 8 Dec (Claude and DeepSeek open), 8 to 10 in
  a real agent session on 9 Dec at 47K context (23.7 and 28.3 tok/s). The lost 50 tok/s are there: memory, not
  context or heat. In that night test macOS compressed and decompressed 200 to 1,200 MB/s of other apps' memory the
  whole time, on the CPU and the memory bus the GPU reads its weights through. Across the 148 logged runs, the engine
  made 14.9 cycles a second when that churn stayed under 50 MB/s (126 runs) and 12.6 above 300 MB/s (4 runs, so a
  lead to measure, not a proof).
- What a cycle is made of, from the engine's own counters: 51.7 ms on a Mac with only Claude Code open (6 Dec), 8.6
  of them waiting for experts read from the SSD; 73.9 ms in the night test with apps open, 15.2 of them on the SSD.
  So the SSD explains 6.6 of the 22 ms lost, and the rest is the GPU's own passes running slower.
- The engine's algorithms were read for waste and none was found: experts are kept by adaptive replacement (ARC), so
  a prompt does not flush what writing routes; SSD reads skip the file cache (`F_NOCACHE`) on 32 readers, with
  read-ahead; its Metal memory is wired; draft rows are chosen by a cost model fitted as it runs; the prompt's own
  tokens are proposed beside the draft's. Fusing its host steps would win about 2 % (measured on 6 Dec). What was
  never profiled is the GPU kernels themselves, four fifths of a cycle.
- The live view made it look worse. Its curves were scaled from the lowest to the highest value shown, so a dip from
  47 to 44 filled their whole height, and reading speed was a running average since the start of the prompt,
  refreshed between the engine's steps, which drew a falling sawtooth on every prompt. Now the curves start at zero,
  and speeds are measured step to step over the last 10 s (reading) and 5 s (writing).
- That session switched to Qwen4 midway, so its whole history, 47,049 tokens, was read at once: 171 s. The prompt
  cache keeps such a history on the SSD for the next request.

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

Built on 8 Dec as an elastic pool behind `SPLASH_LEND_PREFILL=1`. The arena itself is 453 MiB: the plan's prefill
budget covers other buffers too. First trial, Claude and DeepSeek open: the arena went back and forth on every
request, but what it freed went to macOS, which was short, and never to the experts (the governor serves the host
first). That build also started its store at 42 % of the experts instead of 49 %: it kept the stock group of 4 and too
low a floor. Rebuilt with a group of 1 and the plan's own store as floor; not measured yet.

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

Claude and DeepSeek Harness open as in daily use, OrbStack stopped, on AC. One model at a time; every cell is one
bench run under the memory watchdog, with a watch that ends the plan on critical memory pressure, free memory under
5 %, 700 MB more swap or a container starting. Each cell: three answers of 512 tokens and two fresh prompts of
16,000 tokens. Read per cell: the engine's cycles per second, tokens per cycle, reading speed, experts in memory and
found there, MB/s of other apps' memory macOS compresses, swap, heat.

**Phase 1, writing (about 22 min).** Five cells.

| Cell | Engine | Memory cap | Question |
|---|---|---|---|
| base-1, base-2 | tuned | 10.5 GB | First and last: what one run to the next is worth |
| lend | lend | 10.5 GB | Does lending the prompt buffers add anything once its floor is right? |
| cap10, cap95 | tuned | 10 and 9.5 GB | Fewer experts in memory, less compression by macOS: which wins? |

A cell wins when its cycles per second beat both base cells by more than the two differ. If a lower cap wins, the
compression lead holds, and `qwen4 serve` picks its cap from the memory free at start. If none wins, the slow cycles
are expert reads, and the next lever is C.

**Phase 2, reading (about 13 min).** The tuned engine in groups of 1, 2 and 4 chunks (`splash-tuned`,
`splash-tuned-g2`, `splash-tuned-g4`, built). If groups of 4 read a third faster with apps open, the lend engine is
worth its second form: give experts back for the length of a prompt, read it in groups of 4, take them back to write.

**Phase 3, steadiness (about 25 min).** Twenty agent turns on today's setup and on the winner: the spread of
writing and reading speed from turn to turn.

**Then.** The 28 checked tasks on the winner, since no option that loses tasks is kept. The Looped adapter at three
passes against the plain model on the code and hard-math suites, a night of its own.

What to expect: 50 tok/s takes 14.5 cycles a second at 3.45 tokens a cycle. The cycles are the part these phases
can win back with apps open. Tokens per cycle belong to the draft model: on reasoning text (2.9 a cycle) an idle
Mac writes at 42 tok/s too, and no better draft exists for this model yet.

Done when, apps open, the engine keeps 14 cycles a second (50 tok/s on code, 42 on reasoning) and reads a fresh
prompt above 500 tok/s, with the same task scores.
