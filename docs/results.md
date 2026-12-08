# Inference results

Splash 1.7.7, rebuilt with two memory constants changed, runs Qwen4-35B-A3B at about 49 tok/s with a 128K context on a 16 GB MacBook Pro M4. That is twice the speed of tuned llama.cpp on the same files, with more RAM left free and the same score on checked tasks.

Setup: MacBook Pro M4 (10-core GPU), 16 GB, macOS 27.0, model files on the internal SSD. Model: SC117's abliterated Qwen4-35B-A3B, built as Unsloth's UD-IQ2_XXS with SC117's 78 edited tensors copied in by `install/transplant.py` (12.1 GB first file), plus the 11.5 GB n-gram table and the DFlash2 draft. Unless a section says otherwise, Claude Code was open beside the server. All dates are December 2026.

| | llama.cpp 1.1.1, tuned | Splash 1.7.7, rebuilt |
|---|---|---|
| Writing | 25.2 tok/s at 64K, 16.8 at 128K | 48.7 tok/s at 128K under the default 10.5 GB cap, 53 to 54 uncapped |
| Prompt reading | 176 tok/s | 396 tok/s under the cap, 422 to 443 uncapped |
| Lowest free RAM | 7% | 23% under the cap, macOS memory pressure never at warning (12% uncapped) |
| Largest stable context | 64K (128K at 16.8 tok/s) | 128K served, up to 720,000 tokens with the KV cache on the SSD (not tested beyond 47,000) |
| 20-turn session | 21.4 tok/s at the 20th turn | 47.1 and 51.0 tok/s averaged over the 20 turns |
| First token of a new OpenCode session | 5 min 17 s (36,579-token prompt) | 0.1 s from the second session on |

## Server settings

`qwen4 serve` starts Splash with what these measurements kept:

- the rebuilt engine when `install/splash-build.sh` has built it, Homebrew's otherwise;
- a 128K context and one request at a time;
- a 10.5 GB Metal memory cap (`MAX_MEMORY=10500M`);
- the prompt cache kept on the SSD between launches, capped at 2 GiB (`--max-cache-disk 2G`) so that it stays on when the disk fills up;
- the n-gram table cache reduced to 64 MiB (`--ple-memory 64M`), which changes no computation and leaves 130 MiB more for experts;
- recurrent states in fp32, and weights kept loaded for 30 minutes without requests;
- the model's published sampling. The earlier llama.cpp launch forced temperature 0.7, top-p 0.8, top-k 20 and presence penalty 1.5.

`ENGINE=llama qwen4 serve` keeps the earlier llama.cpp launch at 64K.

## llama.cpp against Splash

On the same files, Homebrew's Splash 1.7.7 writes twice as fast as llama.cpp and keeps more memory free. Measured in the overnight campaign of 5 to 6 Dec, Mac rebooted, apps closed, on AC power:

| | llama.cpp 1.1.1 (tuned) | Splash 1.7.7 (Homebrew) |
|---|---|---|
| Writing, 64K | 25.2 tok/s | 48.0 tok/s |
| Reading an 8,000-token prompt | 176 tok/s | 439 tok/s |
| Lowest free RAM | 7% | 26% |
| Peak wired memory | 12,697 MiB | 10,443 MiB |
| Writing, 128K context | 16.8 tok/s | 44.2 tok/s |
| Writing at the 20th turn of a session (47,000 tokens) | 21.4 tok/s | 44.6 tok/s |
| Length of the 20-turn session | 450 s | 195 s |
| Checked tasks passed | 16 of 18 | 16 of 18 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/engines-dark.png">
  <img alt="llama.cpp against Splash on four measures" src="charts/engines-light.png">
</picture>

Both engines fail the same two tasks (base64 decoding and XOR) and both find the two codes hidden in a 16,000-token document.

Why llama.cpp is slow on 16 GB:

- `--fit`, on by default in `llama-server`, keeps 1,024 MiB free on the Metal device and silently moves whole expert layers to the CPU when the model does not fit. The weights alone take 11,107 MiB of an 11,100 MiB budget, so the KV cache and compute buffers are paid for in expert layers of 228 MiB each. Speed follows the layer count: 31.6 tok/s with nothing moved, 24.2 with 8.5 layers on the CPU, 16.8 with 15.
- The public 32 tok/s figure comes from `llama-bench` pp512/tg64, where `--fit-target` is off. The same tool gives 31.8 and 298 tok/s here, against 32.3 and 304 published: the machine and the transplant are not the cause.
- `-ub 2048` costs at 64K: the compute buffer grows from 365 to 942 MiB, 2.5 expert layers. `-ub 512` is better at writing (26.0 against 24.2) and reading (199 against 174).
- llama.cpp's expert cache does not help on Metal in 1.1.1: 97% of requests hit the cache, yet speed stays at the all-CPU level (15.9 against 14.6) and the first answer takes 17 to 23 s.
- MTP at depth 2 gives 25.4 tok/s at 8K with 55% of drafts accepted, below the 31.6 reached without MTP when everything fits on the GPU.
- Open apps cost a lot in reading: the 32K base configuration gave 28.9 and 257 tok/s with apps closed, against 26.9 and 150 with apps open.
- The best single changes at 64K were `--fit-target 512` (27.6 tok/s) and `-ub 512` (26.0). Their combination, expected around 27 to 28 tok/s, was not measured.

## What Splash does with memory

Splash keeps about half of the experts in memory and reads the rest from the SSD on demand. Routing is concentrated enough that 96.6% of the experts requested while writing are already in memory. Its plan, read from `/status` (Homebrew engine, automatic memory, 64K):

- Budget: 11,100 MiB, the Metal limit of 12,124 MiB minus a 1,024 MiB margin.
- Experts: 49% in memory (4,777 MiB), the rest read from the SSD.
- DFlash2 draft: 387 MiB. It produces 2.6 to 3.9 tokens per cycle while writing, with 49 to 63% of proposed tokens accepted. The draft was trained on the original model; its acceptance rate on abliterated weights is not published anywhere else.
- KV cache: 1,466 MiB, room for 139,000 tokens in memory.
- The n-gram table (11.5 GB) is read from the SSD.

Prompt reading tops out near 440 tok/s whatever the setting, because the GPU's compute is the limit, at about 60% of its theoretical throughput for 3 billion active parameters per token. During one prefill the GPU was busy 42,716 ms out of 42,762; the 47 GB read from the SSD in that time did not make it wait. Splash reads 650 MB/s while reading a prompt, and the internal SSD delivers 3,400 MB/s (random 1 MiB reads, 4 in parallel). Splash's prefill accelerators do not apply: the Neural Engine path is for dense models only, and 8-bit activations need an M5 or newer. Kernel choice is already tuned for this GPU: `ops/KernelCalibration.hpp` cites measurements on a 10-core M4 and keeps bf16 activations, since int8 runs at 0.9 times bf16 speed there.

Writing is limited by GPU work, not by the trips between GPU and CPU. Splash makes one round trip per MoE layer and per cycle (40 per cycle of 2.8 tokens) so the CPU can load the experts that are not in memory. `/status` counts 7.2 s of waiting in 28.9 s of writing, but a diagnostic build that timed 10,000 steps showed the GPU computing the resident experts while the CPU works: it idles about 26 µs per step, about 2% of writing. Removing the round trips is not worth the risk. In incoai/splash#895 (M5 Pro), sending the next buffer early gave nothing, and fusing steps into one buffer rebooted the Mac twice.

## The rebuilt engine

Two constants in Splash's source hold back about 900 MiB on this Mac. Changing them moves that memory to the experts and takes writing from 47.9 to 53.0 tok/s (4 runs each, UD-IQ2_XXS, 128K).

| Constant | Change | Effect |
|---|---|---|
| `kPrefillGroupChunks` (`RuntimeArenas.hpp`) | 4 → 1 | Prefill buffers 1,243 → 844 MiB |
| `EngineMemoryPolicy::minimumWorkingSetMarginBytes` (`MemoryPlan.hpp`) | 1 GiB → 512 MiB | Budget 11,100 → 11,612 MiB |

Splash reads a prompt in chunks of 4,096 tokens grouped by 4, so each expert read from the SSD serves 4 chunks. The buffers for those groups stay allocated for the whole session, writing included. With one-chunk groups they shrink by 400 MiB. The margin is how far below the Metal limit Splash stops.

Each engine was measured in alternation with Homebrew's, UD-IQ2_XXS at 128K:

| Engine | Writing (tok/s) | Reading (tok/s) | Experts in memory | Requested experts found in memory | Memory pressure at warning |
|---|---|---|---|---|---|
| Splash 1.7.7 from Homebrew | 47.4, 48.1, 48.3 (32,000-token prompt) | 452 | 50% | 96.0% | never |
| Groups of 2 chunks | 48.9, 48.8 | 443 | 54% | 96.6% | never |
| 512 MiB margin | 47.4, 50.5 | 450 | 55% | 97.5% | 23 to 25% of the time |
| Groups of 2 chunks and 512 MiB margin | 48.5 to 53.7 | 426 to 445 | 59% | 97.4 to 98.1% | 10 to 49% of the time |
| Groups of 1 chunk and 512 MiB margin (kept) | 52.1, 52.6, 52.6, 54.9 | 443 to 444 | 61% | 97.7 to 98.1% | 0 to 28% of the time |
| The same, capped at Homebrew's budget (`MAX_MEMORY=11100M`) | 48.6, 49.1 | 441 | 55% | 97.0 to 97.2% | never |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/tuned-engine-dark.png">
  <img alt="Writing speed per run, Homebrew's engine against the rebuilt one" src="charts/tuned-engine-light.png">
</picture>

- Output: only the memory plan changes. Weights, kernels and sampling are those of 1.7.7. The rebuilt engine scored 27 of 28 checked tasks (XOR missed), against 27, 28 and 27 for Homebrew's. On these short tasks writing goes from 59 to 60 tok/s up to 69.5.
- Memory: lowest free RAM 13 to 14% against 15 to 19% uncapped. macOS memory pressure reaches warning part of the time, swap does not grow, and the memory guard never fired. With other apps open, `MAX_MEMORY=11100M` gives back Homebrew's budget and keeps some of the gain (49 tok/s).
- Prompt reading is unchanged for UD-IQ2_XXS but drops 4 to 12% on larger quants, because one-chunk groups re-read the experts that are not in memory more often (see Quants).

`install/splash-build.sh` rebuilds this engine from the tag of the Splash version Homebrew installed, in under a minute (Xcode needed). It goes into an APFS clone of the Homebrew package that takes no extra space, and the Homebrew install is not modified. After `brew upgrade splash`, the launcher says to run the script again. `SPLASH=/opt/homebrew/bin/splash qwen4 serve` runs Homebrew's engine instead. Making both constants serve options was requested upstream in [incoai/splash#1033](https://github.com/incoai/splash/issues/1033).

## Memory cap

The default cap of 10.5 GB keeps 23% of the RAM free with Claude Code open and macOS memory pressure never at warning, for 48.7 tok/s. Rebuilt engine, one run per cap:

| `MAX_MEMORY` | Writing (tok/s) | Reading (tok/s) | Lowest free RAM | Memory pressure at warning |
|---|---|---|---|---|
| 10G | 46.6 | 397 | 26% | never |
| 10500M (default) | 48.7 | 396 | 23% | never |
| 11100M | 47.6 | 445 | 19% | never |
| auto | 53 to 54 | 422 to 443 | 12% | at times |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/memory-cap-dark.png">
  <img alt="Writing speed and lowest free RAM for each memory cap" src="charts/memory-cap-light.png">
</picture>

- Between 10 and 11.1 GB the writing gap is within measurement noise (the share of draft tokens accepted varies from 44 to 52%).
- Reading drops below 11 GB: with fewer experts in memory, one-chunk groups re-read the SSD more.
- Each 512 MiB given to Splash is worth about 4 tok/s and costs about 3% of free RAM. Peak wired memory: 11.4 GiB in a short run and 11.8 GiB over a 20-turn session uncapped, against 11.0 GiB capped at 11,100 MiB.
- On Homebrew's engine: 46.8 tok/s uncapped and 43.5 at 10 GiB with Claude Code open; 44.1 at 10 GiB and 34.8 at 9 GiB in the overnight campaign.

Set it per launch, for example `MAX_MEMORY=10G qwen4 serve` with more apps open, or `MAX_MEMORY=auto qwen4 serve` on an otherwise idle Mac.

## Context size

128K is the default, and it costs nothing measurable over 64K. On the rebuilt engine, 64K writes at 52.8 tok/s against 52.6 at 128K. On Homebrew's engine at a 10 GiB cap, 128K gave 44.3 against 43.5 at 64K. Smaller contexts (48K and 32K: 49.6 and 45.2 tok/s) gain less than the noise.

In automatic memory mode, Splash reserves KV room for the first 64K tokens whatever `--max-context` is (`StreamedMemoryPlan.hpp`) and gives the rest to the experts. Past what fits in memory, the KV cache goes to the SSD. Splash's documentation counts 33,000 tokens for Claude Code's prompt and recommends about 100K for an agent. `CTX=65536 qwen4 serve` sets another size.

## Long sessions and the prompt cache

Over a 20-turn session (up to 47,000 tokens, 160-token answers), the rebuilt engine averages 47.1 and 51.0 tok/s of writing over the 20 turns, against 44.4 for Homebrew's, and reads new tokens at 368 to 383 tok/s against 386. The cache reuses 90% of the tokens. llama.cpp was at 21.4 tok/s by the 20th turn, and took 450 s for the session against 195 s for Splash.

Writing does not slow down as the session grows. Homebrew engine, turns 1, 10 and 20: UD-IQ2_XXS 46.6, 45.5 and 49.5 tok/s; UD-Q2_K_XL (48K, bf16 states) 24.6, 26.2 and 29.8.

The first message of an agent session is the long wait, and the prompt cache removes it from the second session on:

- OpenCode sends 36,579 tokens with its first message (system prompt, tools and skills, about 5,000 tokens of them skills). At 430 tok/s that is 85 s of reading before any reasoning; llama.cpp at 113 tok/s took 5 min 17 s. pi sends about 5,400 tokens, about 15 s of reading.
- Splash keeps its prompt cache on the SSD (`--persistent-cache`), so it survives a server restart: a prompt sent before shutdown is picked up in 0.1 s after.
- OpenCode reads its skills in parallel, and when a skill exists in both `~/.claude/skills` and `~/.agents/skills` it keeps whichever copy it read last. Its system prompt then changed from one session to the next, and Splash's cache found nothing: 0 tokens reused and 38 to 39 s to the first token on a 16,000-token prompt. With `OPENCODE_DISABLE_CLAUDE_CODE_SKILLS=1` exported in the shell, OpenCode reads only `~/.agents/skills`, and `qwen4 serve` adds the skills found only in `~/.claude/skills` to `opencode.json` (`skills.paths`). Measured: the same prompt over 3 sessions, 10,592 of 10,615 tokens taken from the cache, first token in 0.1 s.
- OpenCode puts the date and working directory at the start of its prompt, and Splash keeps resume points only at the end of turns. The first session of each day and each project still reads the whole prompt.
- pi's prompt (18,041 characters, 4 tools) is the same from one session to the next.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/first-token-dark.png">
  <img alt="Time to the first token of a new agent session, log scale" src="charts/first-token-light.png">
</picture>

## Quants

UD-IQ2_XXS stays the default: no less compressed quant scored better on our tasks, and each GB of file costs about 4.5 tok/s of writing. All are SC117's abliterated builds of Unsloth's quants, run from the internal SSD.

| Quant | First file | KLD (Unsloth) | Writing, Homebrew → rebuilt (tok/s) | Reading, rebuilt (tok/s) | 28 base tasks | 18 code and security tasks |
|---|---|---|---|---|---|---|
| UD-IQ2_XXS | 12.1 GB | 0.194 | 47.9 → 53.0 | 443 | 27 and 28 | 14 |
| UD-IQ2_XS | 13.0 GB | 0.162 | 37.6 → 43.7 and 46.6 | 418 | 26 | 13 |
| UD-Q2_K_XL | 16.2 GB | 0.093 | 29.9 → 33.6 | 427 | 27 and 28 (28 on the rebuilt engine) | 13 |
| UD-Q3_K_XL | 19.4 GB | 0.057 | 21.3 → 25.4 and 26.2 | 389 and 398 | 28 | 14 |
| UD-IQ2_XXS + Looped adapter, 2 passes | 12.1 GB + 24 MB | not published | 30.1 → 38.4 | 308 | 27 (26 and 27 on the rebuilt engine) | 14 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/quants-dark.png">
  <img alt="Writing speed against KLD per quant" src="charts/quants-light.png">
</picture>

- KLD is Unsloth's published distance to the full model. It is the only measure here that separates the quants: UD-Q2_K_XL is twice as close to the full model as UD-IQ2_XXS.
- Our tasks do not separate them. On the 28 base tasks the differences come down to one or two tasks (XOR, ROT13). On the 18 code and security tasks, all five pass the same nine; the other failures move from task to task, and no category improves with quant size.
- On the 18-task run (medium reasoning effort, which Splash reads as high, 8,192 tokens per answer, 10.5 GB cap), half of the failures (11 of 22) were empty answers: the reasoning used up all 8,192 tokens. The other 11 were checked one by one: SQL that does not run under SQLite, one wrong character when decrypting the XOR (three quants), malformed base64 in the JWT, the 64-bit bound of the varint misplaced, infinite recursion, a path that does not reach `/etc/passwd`, and mispredicted program output. Lowest free RAM was 20 to 27% for all five.
- The same run took 15 minutes on UD-IQ2_XXS (57.8 tok/s) and 33 minutes on UD-Q3_K_XL (23.1 tok/s): a less compressed quant brings no measurable gain on these tasks and costs up to 2.5 times the speed.
- On the rebuilt engine, the share of experts in memory goes from 45 to 56% for UD-IQ2_XS, 32 to 39% for UD-Q2_K_XL and 23 to 30% for UD-Q3_K_XL. For UD-Q2_K_XL, requested experts found in memory go from 90 to 94%. Draft tokens accepted: 43 to 45% for UD-IQ2_XS, 57 to 63% for UD-Q3_K_XL.
- With the rebuilt engine, UD-IQ2_XS and UD-Q3_K_XL bring the lowest free RAM down to 10 to 13%, and memory pressure reaches warning at the end of each run, with no swap growth.
- The 3-bit quant makes the same agent mistakes as the 2-bit one (see [agent.md](agent.md)).
- With 24 GB of RAM, UD-Q2_K_XL would have nearly all its experts in memory. This is an estimate, not a measurement.

`qwen4 model <quant>` installs a quant if needed and makes it the one served, for example `qwen4 model UD-Q2_K_XL`. The n-gram table, the same for all quants, is stored once and hard-linked into each quant's folder. With `QWEN4_ARCHIVE` set to a folder on an external disk, the other quants move there and come back from there instead of the network.

## Looped adapter

The Looped Qwen4 adapter (`LOOP=2 qwen4 serve`) runs layers 12 to 28 twice per token. Its authors report +5.7 points over 8 benchmarks for the base model. Splash accepts it with the transplant GGUF.

- Speed: on Homebrew's engine it cost a third of writing and reading (30.1 tok/s, 307 reading, 35% of experts in memory). On the rebuilt engine it writes at 38.4 tok/s, reads at 308, keeps 51% of experts in memory, and memory pressure never reaches warning. That is faster than UD-Q2_K_XL (33 to 34), another route to a smarter model.
- Quality: it was trained on the original model, not on the abliterated version, whose layers 8 to 33 are modified. Its effect here is measured only on our tasks: 27 of 28 (26 and 27 on the rebuilt engine), and 14 of 18 code and security tasks (7 code, 7 security), in 23 minutes against 15 without it.

## Measured and rejected

Options that lost quality:

- Recurrent states in bf16 (`--state-format bf16`): 70 MiB more for experts, but 25 and 26 of 28 tasks over three runs, against 27 and 28 in fp32.
- `--weights auto`: the GGUF's 16-bit tensors weigh only 68 MiB, and the draft stays in bf16 (406 MB). Measured 43.0 tok/s writing and 377 reading, with 46% of draft tokens accepted against 54%. The option changes the model's computation.

Options that lost speed or memory:

- Splash PR #905 (capped transit), built from the 1.7.7 sources: +1% writing, −4% reading, 43% of experts in memory.
- Splash PR #1005 (aligned table reads): 44.7 to 47.2 tok/s against 47.2 to 47.5.
- A fixed expert store, `--expert-memory 6.25G`: 66% of experts in memory and 98.6% found there, but only 50.1 tok/s. The fixed store is wired in full (12,058 MiB peak), memory pressure is at warning 79% of the time and free RAM falls to 10%. `--expert-memory 6.75G` is refused at 128K: it leaves KV room for only 40,945 tokens.
- A second rebuilt engine with groups of 2 chunks, at the 10.5 GB cap: reading 437 and 446 tok/s against 417, writing 47.0 and 46.0 against 49.3, 4% fewer experts in memory. A near-even trade, for a second engine to maintain.
- Less than 14 GiB free on the disk: Splash turns its SSD cache off and keeps 15% fewer experts in memory (42 tok/s). `--max-cache-disk 2G` keeps the cache on (47.2 to 47.5).
- Raising macOS's GPU memory limit (`sudo sysctl iogpu.wired_limit_mb=12800`): in automatic mode Splash then takes 12,288 MiB, but refuses to start with Claude Code open ("not enough free memory to start (1327 MiB reclaimable, 1638 MiB protected for macOS)"). During the test, free RAM fell to 8% and swap grew by 620 MB. Under a cap, Splash does not use the higher limit. The setting resets at reboot, or at once with `sudo sysctl iogpu.wired_limit_mb=0`.
- An external USB SSD: 660 MB/s in random 1 MiB reads, against 3,400 for the internal disk. Splash waits for the disk; the two quants measured from it wrote at 31.3 and 12.5 tok/s and read at 380 and 149. Those runs were discarded. Run the model from the internal SSD.

Options with no gain:

- `--verify-rows all`: 45.6 tok/s against 44.3 and 45.1. No speed gain, but it makes output reproducible (see [agent.md](agent.md)).
- Contexts of 48K and 32K: gains within noise.
- Removing GPU and CPU round trips: about 2% to gain (see above).
- Prefill groups smaller than one chunk: this would mean changing the chunk size, and with it the context the DFlash2 draft sees. Not tried.

Not available:

- Another DFlash2 draft (Hugging Face search, 6 Dec): none usable. They are quantized copies of RadixArk's draft (FP8, NVFP4, 4-bit), a draft trained for another Looped model, a format for an RTX 4090 engine, and a project still training.
- A newer Splash: none on 6 Dec. `main` is exactly 1.7.7 (26e237f, 5 Dec), and the work branches predate it.

## GSQ-RCO IQ2_S: partial

`SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF` applies the same abliteration to ISTA-DASLab's non-uniform GSQ-RCO quant. Only a partial speed measurement exists; quality is not measured yet.

- First file 13.4 GB against 12.1. Its KLD of 0.069 uses SC117's protocol and cannot be compared as is with the 0.194 Unsloth publishes for UD-IQ2_XXS.
- Splash accepts it with Unsloth's n-gram table, and `qwen4 model GSQ-RCO-IQ2_S` installs it.
- Speed, measured in the daytime and interrupted twice by memory pressure with other apps open: 31 to 33 tok/s writing and about 390 reading, against 54 and 422 for UD-IQ2_XXS on a free Mac. 42% of experts in memory; the draft accepts as much as before (2.5 to 2.7 tokens per cycle).
- A full run (speed, then the offensive and code tasks) was scheduled for early 8 Dec; its results are not in these notes. UD-IQ2_XXS remains the default.

## Known Splash issues

- Empty answers after long reasoning (issue #978, open): the model emits an end-of-text token inside its reasoning. One OpenCode user on 1.7.7 saw 6 of 9 long steps stop with the original tool definitions and 0 of 19 after rewriting the tool schemas. Not reproduced here; low reasoning effort reduces exposure.
- Cold n-gram table: 13 to 16% less writing when the table is not in the file cache (PR #1005). On 16 GB it does not stay there.
- Output is not reproducible from run to run with `--verify-rows auto`, the default (see [agent.md](agent.md)).

## How the measurements were made

- One configuration at a time with `research/bench.sh`, under `serve/memguard.sh`, which kills the engine before macOS runs short of memory. Each run waited for memory to settle and the Mac to cool down; macOS thermal pressure reached 2 after one step and 1 during sessions. No run failed and the guard never fired during the engine and tuning runs.
- Speed: writing over three generations of 256 tokens, reading over long prompts (8,000 tokens in the engine comparison). `MODE=chat` measures through the chat API, so both engines follow the same protocol. `research/probes.sh` records the machine before, during and after each run: paging, disks, GPU, heat, processes and where the model's memory is.
- Noise: writing varies by ±3 tok/s from one generation to the next, because the share of draft tokens accepted changes with the text. The share of requested experts already in memory, read from `/status`, is the most stable indicator. Rebuilt engines were measured in alternation with Homebrew's.
- Conditions: the engine comparison ran overnight with the Mac rebooted, apps closed and on AC power. The Splash tuning ran on 6 Dec with Claude Code open. macOS photo analysis (`mediaanalysisd`) ran at 60 to 120% CPU during all the 6 Dec runs, the same for every engine. With it paused for one run: 51.3 tok/s writing and 423 reading, against 49.1 and 388 with it running (one run each), so −4% writing and −8% reading. Once it finishes, real speeds should sit a little above the measurements.
- Quality: the base suite of `research/quality.py` (18 tasks in the engine comparison, 28 later) runs at temperature 0 with a fixed seed, so a digest of all answers shows whether an option changed anything and the score shows whether it cost correct answers. The 18 code and security tasks run the model's answers instead of comparing text.
- Summaries of every run are under `research/results/bench/`. The raw run folders are not in the repository.
