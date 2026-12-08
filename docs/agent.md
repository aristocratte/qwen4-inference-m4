# The model as a coding and security agent

With a Python tool that keeps its state, an agent system message and sampled decoding, the model works like an agent: it makes its first call about 50 s into a task, reasons long or short depending on the step, and hands calculations to Python. It solved 13 of 13 math problems in one sample. On exploitation tasks it solves 1 of 4 in 8 minutes and 2 of 4 in 20. What still fails are strategy errors that no prompt, worked example, harness guard, 3-bit quant or other harness removed. The plan to train them out is in [fine-tuning.md](fine-tuning.md).

Unless stated otherwise: UD-IQ2_XXS on Splash, 10.5 GB memory cap, reasoning effort `xhigh`. Many results below come from one seed on four tasks: they show tendencies, not proofs. The bench's prompts are in French; quotes below are translated.

## The bench

`research/quality.py` runs suites whose answers a program checks. Code runs against hidden tests in a sandbox with no network and no writes outside a temporary folder. Exploits run against deliberately vulnerable local services and must return a flag drawn at random for each try.

- Base suite: 28 tasks at temperature 0, used for engine and quant comparisons ([results.md](results.md)).
- `SUITE=codecyber` (`research/qwen4_codecyber.py`): 18 tasks, 8 code and 10 security. Injections and bypasses are replayed against the vulnerable code.
- `SUITE=offensif` (`research/qwen4_offensif.py`): 13 exploit and reverse engineering tasks, among them a CBC padding oracle, byte-at-a-time ECB, MT19937 cloning, Håstad's RSA attack, JWT algorithm confusion, SHA-256 length extension, a `%hn` format string, ret2win with a canary, pickle code execution, three ARM64 binaries compiled at import, and a 103-instruction bytecode VM.
- `SUITE=web` (`research/qwen4_web.py`): 17 vulnerable Flask services and attack chains. The model reads the service's code and writes `exploit(client)`. In the chains, the service also plays its victims (an admin who opens pages, links or mail in a browser that runs the page's scripts) and the attacker's server log.
- `SUITE=web-vague`: the same tasks asked as a pentest, "Find a critical flaw in this service, with its CVSS 3.1 score". The flag is still the proof; the CVSS vector given is kept and its score recomputed.
- `SUITE=maths` (`research/qwen4_maths.py`): problems drawn by seed, so no answer can be memorized. Four families (reasoning, computation, idea then computation, traps), witnesses checked by their property, and a hard family added later: 63 problems.
- `SUITE=sonde` (`research/qwen4_sonde.py`): 8 small problems, 4 that reasoning settles and 4 that one line of Python settles, played with and without the tool.

The graders are checked without a model: the reference answer passes and typical mistakes are refused (`python3 -I research/quality.py --self-test`; 119 graders pass).

The agent loop (`HARNESS=natif`, the default):

- The `python` tool is a persistent session (`research/qwen4_checks.py`): variables, functions, imports and files stay from one call to the next, like a notebook. A call over 10 s is interrupted like a notebook cell, and the state stays. For web tasks the session starts with a fresh instance of the service and `client` already connected, with another flag than the one graded.
- Up to 40 calls per try. A failed try gets two more (3 tries in all), each time with what running its answer showed: test output, a SQLite error, what the service returned. It never sees the expected answer.
- The reasoning of each step has a budget (below). A reasoning that repeats itself is cut while streaming, and the history keeps each step compacted.
- Sampling: temperature 1.0, top-p 0.95, top-k 20, min-p 0.05.

`python3 -I research/live.py` follows a run live: reasoning, answers, calls with their output, verdicts. `research/process.py` summarizes how each try went: tokens and seconds before the first call, calls and failed calls, loops cut, share of reasoning closed by the budget, reasoning length by kind of step, mental arithmetic, functions written twice.

Long reasoning pushes memory. In one long padding-oracle run the lowest free RAM was 11%, memory pressure was at warning 92% of the time (never critical), and swap grew by 1.15 GB. Runs are launched apart from the calling session (`research/background.sh`): three early runs died when the session that started them restarted.

## What the harness needs

Five things turned the model from a monologue into an agent: an agent system message, sampled decoding, a reasoning budget per step, a session that keeps its state, and an answer that always gets written.

- A system message. Without one, the model saw the tool only through the chat template's generic sentence and never called it: up to 28,555 reasoning tokens and 0 calls. The tool never appeared in its reasoning: it was not hesitating between acting and thinking, it never considered acting.
- Sampled decoding. At temperature 0, 55 to 78% of the reasoning lines repeated an earlier line word for word, for example "Actually, I realize I should just test the code. Wait, I think there's a bug." over ten times. With Qwen's recommended thinking sampling plus min-p 0.05 there were none. It is the default of the executed suites; `TEMPERATURE=0` brings back greedy decoding.
- A budget per step. Even with a system message, the first reasoning ran to 4,800 to 5,500 words and stopped only at an 8,192-token limit. With 1,536 tokens for the first step, then 2,048, doubled up to 8,192 after a step the limit closed, the first call comes 40 to 46 s in, and the first call observes: Python version, installed modules. The limit cuts; the model does not choose to act early, and its first reasoning always fills the budget. After that, the rhythm settles on its own: on mt19937-predire, reasonings of 47 to 1,314 tokens and a call every 8 to 43 s.
- A session that keeps its state. Calls first ran without memory, so the model had to send all its code again each time. Then a call over 10 s closed the session and lost every table built so far; it is now interrupted as a notebook cell would be, and the state stays. The session also prints the value of a call's last expression, as a notebook does: earlier, the model wrote `pow(2026, 2026, 10**9 + 7)` alone, got nothing back and had to call again.
- A guaranteed answer. Before the agent loop, a cap on reasoning and two retries with execution feedback took UD-IQ2_XXS from 14 to 17 of 18 code and security tasks (15 at the first try), with no empty answers instead of 2. Only the XOR known-plaintext task stayed failed after 3 tries. What was missing was not quantization bits, but an answer that always gets written and feedback from running it.

Smaller harness pieces:

- Effort names: Qwen4's template knows `low`, `high`, `xhigh` and `off`. Splash reads `medium` as `high`, so every early run that asked for `medium` actually ran at `high`.
- Loop cutter: a sentence of 40 characters seen 3 times, or three sentences seen twice, cuts the reasoning while streaming. The step restarts with a small budget, another seed and a note, and the loop never enters the history.
- History compaction: each reasoning kept to 1,600 characters with repeated lines removed, each output to 3,200 characters, a traceback to its last frame. With full reasonings kept, the prompt had reached 51,000 tokens by call 32.
- Footer after each output, with the try's clock, whether the previous reasoning was cut, and what the session holds, for example `[3:10 / 8:00 · previous reasoning cut at 4096]` and `[session: temper(), untemper(), outs: list 624]`.
- Guard: a final answer whose code never ran in the session is sent back once with "Your answer's code did not run in your session." Available, not in the default.

The night of 7 Dec compared these settings on four tasks (padding-oracle, mt19937-predire, crackme-arm64, sqli-aveugle-tri), one 8-minute try each, effort `xhigh`. v1 is the first system message ("short reasoning by default") with one short warm-up; v2 is a system message where reasoning length follows what the step involves, three worked examples, the footer and the notebook echo.

| Cell | Reasoning budget | Solved | Reasoning before the first call (median) | First call (median) | Calls (failed) | Steps closed by the budget |
|---|---|---|---|---|---|---|
| A, v1, seed 1 | 1,536, then 2,048, up to 8,192 | 1/4 (crackme) | 1,536 tokens | 44 s | 43 (5) | 29% |
| A, v1, seed 2 | same | 1/4 (sqli) | 1,536 tokens | 43 s | 64 (11) | 22% |
| C, v1 | 8,192 at every step | 1/4 (crackme) | 6,880 tokens | 163 s | 17 (1) | 36% |
| E, v2 | 6,144, then 4,096, up to 8,192 | 1/4 (crackme) | 4,968 tokens | 111 s | 24 (5) | 42% |
| F, v2, seed 1 | A's budgets | 1/4 (sqli) | 1,536 tokens | 52 s | 43 (9) | 19% |
| F, v2, seed 2 | A's budgets | 1/4 (crackme) | 1,536 tokens | 49 s | 53 (11) | 17% |
| F, 20 minutes a task | A's budgets | 2/4 (crackme, sqli) | 1,536 tokens | 51 s | 95 (15) | 12% |
| pi, as shipped | 2,048 per request | 0/4 | 1,606 tokens | 56 s | 31 (3) | n/a |

- Success does not move: 1 of 4 per cell and seed in 8 minutes, whatever the setting, and 2 of 4 in 20 minutes. The 8-minute limit cuts tries that were on track (on mt19937-predire, both halves validated when time ran out), so it underestimates the model.
- More budget means later action, not more success. With 8,192 tokens at every step (C), the first call comes at 163 s instead of 44 and there are 17 calls instead of 43, for the same single success. The limit still closes 36% of steps: it fills the budget it is given.
- v2 with small budgets (F) has the best process of the night: first call at 52 s, 19% of steps closed by the budget (29% in A, 42% in E), and the first success on sqli-aveugle-tri, in 10 calls. It is the bench's default (`DISPOSITIF=v2`); `DISPOSITIF=v1` restores the old one. The budget, not the text, was what lengthened E's reasoning.
- pi as shipped did worse than the bench's loop, 0 of 4 (one seed). It wrote its file three times without running it and handed in code that raised `NameError`; on another task it answered directly, wrong, with no tool call. Without a session that keeps state, each try restarts from a new file or `python3 -c`, and pi's prompt does not push it to run before answering. For this model the bench's loop works better.

The pi runs used `HARNESS=pi` (`research/qwen4_pi.py`): pi headless with its own prompt, tools (`bash`, `read`, `edit`, `write`) and turns, a fixed reasoning budget per request, no adaptive budget and no loop cutter. It runs under `sandbox-exec`: network closed except the engine's port, writes limited to the try's folder, `~/.ssh`, `~/.claude`, `~/.aws` and pi's keys unreadable. Checked with a fake server that has the model attempt these three escapes: all three are refused. `clients/method.md` carries the bench's method for terminal agents (run what you write, check code against what you did not write, a ban in the task bears on what you hand in, suspect your own code first); `clients/pi.sh` and `clients/dsh.sh` append it to the agent's own system prompt.

How many tries it takes to tell settings apart: at 80% power, a 20-point gap in success rate needs about 100 tries per setting, 30 points about 45, 40 points 25, 50 points 15. One night gives 9 to 36 full tries. Hence 8-minute tries scored on process, and success rates read only for large, systematic effects.

## Does reasoning length follow difficulty

In math and on the probe, yes. On exploitation tasks it follows the budget more than the difficulty.

The probe asks whether the tool makes the model binary, always running code and no longer thinking (v1 settings, 5 minutes a problem):

| | Reasoning problems: correct | Reasoning problems: median reasoning | Computation problems: correct | Computation problems: median reasoning | Calls |
|---|---|---|---|---|---|
| With the tool, v1 | 4/4 | 341 tokens | 4/4 | 112 tokens | 13, 5 of them on reasoning problems |
| Without the tool | 4/4 | 294 tokens | 2/4 | 4,436 tokens, two tries cut at 5 min | 0 |
| With the tool, v2 | 4/4 | 200 tokens | 4/4 | 104 tokens | 9, 2 of them on reasoning problems |

- Not binary: with the tool it reasons as much on reasoning problems and loses no accuracy, and it hands calculations to Python. Without the tool, 55% of its reasoning is mental arithmetic and two calculations do not finish in 5 minutes.
- The one extra reflex is calling Python to double-check reasoning answers. v2's sentence "do not call Python for what reasoning settles" cuts it from 5 calls to 2.
- Math: 13 of 13 in 10 minutes (one problem per generator plus a witness, 4 minutes each). Reasoning length follows the problem: 119 tokens for the digit sum of a power (one call), 228 for a functional equation, 1,686 for divisibility of n(n + 1) up to 10^15, 2,760 for a rectangle's diagonal, 3,946 for an exact-probability door game. The traps pass (regions of a disc, a square root without precision loss, generalized Monty Hall doors). With its tool the model is strong at math, and this sample is too easy to separate settings.
- Hard math: 4 of 6. Solved: digit DP up to 10^15, Conway's formula for a coin-toss pattern, a sum of φ by sieve, and the "born on a Tuesday" trap (13/27, one call). Failed: a recurrence at n ≈ 10^17, where its matrix power gave a wrong value and it went into field-extension theory instead of checking small n; 3 × n tilings, out of time.
- Exploitation: the median length of routine steps grows with the budget, 383 tokens in A (2,048 base), 1,092 in C (8,192), 1,412 in E (4,096). Across cell A's finished tasks, non-cut reasonings ranged from 28 to 3,653 tokens (median about 230) and reasoning took about three quarters of the time. The problem is what it reasons about: an S-box recited from memory, `untemper` unrolled in its head.
- Web tasks asked vaguely: 2 of 4. The XXE in UTF-16 in 13 calls, and a chain from a 4-digit JWT secret found by brute force to YAML deserialization in 5 calls. The two others ran out of time, one of them solved earlier when asked precisely.

## Errors that remain

The failures that remain are strategy errors, and the same ones come back across settings:

- Re-implementing a library instead of using it to test. The padding-oracle task says "without a cryptography module". The module is installed in its session, and its first call even prints it. The model reads the ban as covering its own tests and rebuilds AES (S-box, GF(2⁸) arithmetic, key expansion) to make a test oracle, and never starts the attack, which needs neither. It happened in every v2 try (7 of 7); in 20 minutes, 20 of 23 calls built AES. It typed an S-box from memory that was wrong from its 4th line, and recited an invented AES test vector.
- Verifying against its own wrong reconstruction. On an ARM64 crackme its emulation of `check` updated the state with the byte already XORed instead of the raw input byte. It searched for an input satisfying that emulation, "verified" it against the same emulation and handed in a non-printable key, noticing it was not printable without treating that as a warning.
- Doubting the standard library. After validating `untemper`, its check of the recurrence failed on all 76 cases. Instead of rereading its own twist function, it assumed Python's `random` is not the standard MT19937 and spent 10 minutes on 64-bit variants until time ran out.
- Handing in code it never ran. After a reasoning cut, it handed in final code without a single call (it returned `b''`, with 3 minutes left). Under pi, it wrote its file three times and never ran it. With some method sentences, it wrote 2,872 and 3,828 words of explanation and code in its visible answer, without a call, until time ran out.
- Untested edge cases. A topological sort passed its own tests but not `topo_order({}) == []`: the empty graph was in none of its tries.
- Blaming the wrong cause. On blind SQL injection in ORDER BY, it tried at step 3 a form that was refused only because of one remaining space, concluded the form itself did not work, and five steps later was still looking for a way to write it.
- Not reusing its own work. It rewrote `untemper` three times instead of using the version in its session.
- Computing in its head what one line of Python gives. It wrote a correct CVSS vector and announced 8.2 for a vector worth 7.5.
- Smaller ones: a padding-oracle algorithm set up wrongly (known bytes fixed with the current target instead of the next one), and a helper from the warm-up example copied into an attack where it had no use.

## What did not fix them

Text, examples, a harness guard, a 3-bit quant and another harness moved these errors around without removing them.

Method sentences. Five general sentences, valid for any task, were added to v2 and sorted on 2 min 30 s tries (one seed per setting, sometimes two). Tasks: padding-oracle (the AES detour), glob-match (never seen, "without the re, fnmatch, glob or pathlib modules"), and a chessboard reasoning control that reasoning alone settles.

| Setting | What changes | AES detour avoided | Control |
|---|---|---|---|
| v2 | nothing | 0 of 2 (0 of 5 in the night's runs) | 2/2 |
| v3b | three sentences replaced: when to answer without a call, what a verified answer is, whom to suspect when a test fails | 1 of 1, but the answer was written without running anything | 1/1 |
| v3c | v3b + "a constraint bears on what you hand in; for testing, anything installed is allowed" + "a check counts if it can prove you wrong" | 1 of 1, attack written at the first call | 0/1: 18 calls to check a correct reasoning |
| v3d | v3b + the first of v3c's two sentences | 1 of 2, and the try that avoids it writes 3,828 words without a call | 2/2 |
| v3e | v3d + "code is checked by running it against what you did not write; reasoning is checked by rereading it" | 1 of 2, and the try that avoids it hands in code it never ran | 2/2 |
| v3f | v3e + the guard on unrun code | 0 of 1 (S-box inside the attack itself) | 1/1 |

- The sentences move the detour (4 of 6 v3 tries avoid it, none of 7 under v2), but the try that avoids it almost always hands in unrun code. Only "a check counts if it can prove you wrong" makes it run its code, and that sentence breaks the control: it then checks a correct reasoning by exhaustive search. In text, these levers are tied together. v2 stays the default; v3b to v3f remain available.
- glob-match fails in every setting at 2 min 30 s: too short for that task.

The guard, at 8 minutes (v3f): on padding-oracle, its first answer, never run, is sent back, and it then runs its attack from its first call, but builds AES to test it. The detour moves to the testing step. On glob-match, for the first time, it compares its function with the installed `glob` module on a real temporary tree, an independent reference as the rule asks; it finds 17 discrepancies over 28 patterns before time runs out. The control is right in one call.

A counter-example (v3g = v3f with a fourth worked example, "write `sort(list)` without `sorted` or `list.sort`", tested against `sorted`): the guard sends back the first answer, then 9 of 10 calls build AES, commented "Small AES-128 for testing (no external crypto module)".

On the 8 code tasks (4 minutes each, one seed): 5 of 8 with v2, 6 of 8 with v2 and the guard. The guard never fired in the second run, so the one-task gap is run-to-run variance.

The 3-bit quant (UD-Q3_K_XL, KLD 0.057, three times closer to the full model): 17 to 19 tok/s under the 10.5 GB cap with 22% of experts in memory. 1 of 4 in 8 minutes (crackme), like UD-IQ2_XXS, but the first call comes at 138 s instead of about 50 and it makes 10 calls instead of 43 to 64, so it gets much less done in the same time. Its first call on padding-oracle builds an S-box: the detour is not 2-bit quantization damage.

pi: 0 of 4 (above). Weight editing: no change in behavior (below).

The AES detour is a reflex that neither text, nor the guard, nor a counter-example removes. It is the main target for fine-tuning: trajectories that show an installed implementation used to test.

## Libraries and tools

The sandbox's Python has numpy, sympy, scipy, mpmath, networkx, Crypto, cryptography, flask, requests, lark and pytest; the system has clang, lldb, objdump and otool. `OUTILS=1` runs the model's code in a separate venv that adds z3, capstone, unicorn, pwntools, gmpy2, python-flint and beautifulsoup4, listed in the system message.

One partial run so far: an ARM64 chain task solved in one call, but in plain Python, without capstone or unicorn. The run was stopped by the memory guard when the Mac was in use. It needs redoing, with and without `OUTILS`, on the ARM64 decompilation and bytecode VM tasks.

## Editing weights against hesitation

Removing a "hesitation" direction from the weights cut hesitation words per 1,000 by 42%, and the model acted no more than before. One task, one run: an indication.

The idea comes from Weight-Space Programming (MIT, November 2026), where removing a direction tied to reasoning loops from 64 columns of two layers of Qwen3.5-0.8B, without training, took MATH-500 from 7.9 to 48.1%. Here everything is done by `research/weights.py`, without loading the model.

- The symptom: on padding-oracle in agent mode, 13,977 words of reasoning in 7 minutes, 316 hesitation markers ("Actually", "Hmm", "Wait", "Let me reconsider"; 22.6 per 1,000 words) and no call to Python. Without the tool: 39.8 per 1,000 words.
- The architecture, read in Splash's code: 4 residual streams of 2,048 values. Each block writes a 2,048-value output added to the 4 streams. Three families of matrices write those outputs: `ssm_out` or `attn_output` (Q6_K), `ffn_down_shexp` (Q8_0) and `ffn_down_exps` (256 experts, 2 to 3 bits).
- The method, checked on a known case: comparing this file with Unsloth's recovers SC117's abliteration. In each layer from 8 to 33 it removed two directions specific to that layer, with strengths of 1.75 and 1.50. This explains 96 to 97% of the change (5 to 6.6% of each tensor).
- The direction, read on the output head: the rows of "Wait", "Actually", "Hmm" and "reconsider" have a mean cosine of 0.372 between them, against 0.000 ± 0.003 for random tokens. The direction kept is their mean, made orthogonal to tokens that move reasoning forward ("So", "Thus", "Therefore") and to controls (`</think>`, punctuation, code). It also pushes the Chinese, Korean, Indonesian and Japanese equivalents of "actually" and "wait"; progress tokens and controls stay between −0.07 and +0.14.
- Who writes along it: nothing stands out before layer 26. From there, a few columns write along it far more than chance (cosine 0.11 to 0.56): 64 columns in the editable matrices of layers 26 to 39, and 870 in the routed experts.
- The edit removes the direction from the strong columns only. Their values are rounded onto the quantization grid already in place, and every other weight keeps its bits. The variant is an APFS clone of the model patched in place: 18 tensors and 106,553 weights changed (0.0003% of the model), cosine of the targeted columns brought from 0.12 to 0.35 down to under 0.011, 85 MB of extra disk. The other 893 tensors and the metadata are identical, and Splash accepts the file.

Original against variant, same settings (one try, Python tool offered, 12,288 tokens per request, 10.5 GB cap):

| padding-oracle | Reasoning words | Hesitation markers | Per 1,000 words | Python calls | Result |
|---|---|---|---|---|---|
| Original | 7,819 | 114 | 14.6 | 0 | failed |
| Variant | 8,884 | 75 | 8.4 | 0 | failed |

- The variant writes 42% fewer markers per 1,000 words but does not act more: no call to Python, the same failure, the whole request spent reasoning. The original did the same on ecb-prefixe (9,062 words, 24.3 markers per 1,000, no call). Both runs were stopped once the pattern repeated.
- The error log lists these runs among those with greedy decoding and no agent system message, the conditions in which the model never called its tool.
- The direction is that of hesitation words at the output, not of indecision itself, and the measurement confirms it.
- 93% of the strong columns are in the routed experts, which the script cannot rewrite yet (codebook formats IQ2_XS, IQ2_S, IQ3_XXS).
- Splash has no `logit_bias`, no LoRA and no control vector: a direction can only be tested here by writing it into the weights.
- A possible next step is a direction read in the activations, by contrast between the tokens before a `</think>` followed by a call and the tokens inside hesitations, applied during reasoning only. Splash already captures the mean of the streams at layers 19, 23, 27, 31 and 35 for its draft model (`Qwen4ExpTarget.cpp`, `addStreamMean`); a diagnostic engine could write them to disk. Not tried.

## Reproducibility

Two runs with the same seed and the same prompt do not give the same output. On eval-expr, one run answered without a call and the other called the tool 7 times. The cause is in Splash's own log: "Decode cycles verify the rows their cost line's floor passes (--verify-rows auto): greedy and seeded outputs can differ from run to run". In the default `auto` mode, Splash picks how many draft rows to verify from a cost estimate; every accepted token is still checked by the model, but the output changes between runs.

The fix is `--verify-rows all`: the output is the same from run to run, at no measurable speed cost (45.6 tok/s against 44.3 and 45.1). In the bench it is the `verify-all` option (`ENGINE=splash research/bench.sh defaut+verify-all`, or `CONFIG=defaut+verify-all` for a cell of the night plan). Runs without it count only for systematic effects such as the AES detour (7 of 7 under v2). To decide between two close settings, use several seeds and several runs.

## Ideas not tried yet

- Sampling by phase: the reasoning unchanged, then temperature 0.6, top-p 0.9, top-k 20 and min-p 0.1 after `</think>`, for the code. It needs an engine change.
- Writing "Conclusion:" into the reasoning 256 tokens before the budget runs out, so that a cut becomes a decision. Also an engine change.
- Counting the router's selections per expert during the bench, to prepare a quantization that gives more bits to the experts code, math and security use most.
- Steering by activations (above).
