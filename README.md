# Qwen4-35B-A3B on a 16 GB Mac

Run a 35B mixture-of-experts model on a MacBook with 16 GB of RAM at about 50 tokens per second, with a 128K
context and your other apps still open. One command installs it, one serves it, and OpenCode, pi or DeepSeek
Harness use it as their model.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/hero-dark.png">
  <img alt="At the default settings: writing 48.7 tok/s at 128K context, reading 396 tok/s, 0.1 s to the first token with a cached prompt, 23 % of the RAM still free. MacBook Pro M4 16 GB." src="docs/charts/hero-light.png">
</picture>

```bash
git clone https://github.com/aristocratte/qwen4-inference-m4
cd qwen4-inference-m4
./qwen4 install     # checks the Mac, installs Splash and the model, sets up your agents
./qwen4 serve       # the server on http://127.0.0.1:8091, with a live view
```

Apple Silicon with 16 GB, macOS 26 or later, Homebrew, and 25 to 50 GB of free disk depending on the model. Xcode
is optional: it builds a faster engine.

## Roadmap

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/roadmap-dark.png">
  <img alt="Done: tuned Splash at 49 tok/s, one-command install with pinned and checked files, live server view and memory watchdog, OpenCode, pi and DeepSeek Harness set up, an agent bench. Measuring: the Looped adapter on code and math, the GSQ-RCO IQ2_S quant. Next: fine-tuning against the agent's mistakes, tool-call failures per agent, MTP or a longer draft in Splash, the two constants as Splash options, measurements from other Macs." src="docs/charts/roadmap-light.png">
</picture>

<details>
<summary>What each item means</summary>

- **Looped adapter.** `LOOP=3 ./qwen4 serve` runs the middle layers three times a token with
  [sliderforthewin's adapter](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B). Its author's controlled
  re-test found no overall gain, but 46 to 49 % shorter reasoning on tool use and code repair. To measure: three
  passes against the plain model on this repo's code and math suites, same memory cap for both.
- **GSQ-RCO IQ2_S.** SC117's abliteration on ISTA-DASLab's non-uniform quant, 1.3 GB larger than UD-IQ2_XXS (KLD
  0.069 by SC117's protocol, not comparable as is with Unsloth's figures). 31 to 33 tok/s so far, measured under
  memory pressure. To measure with the Mac idle, then into `qwen4 model` if it holds.
- **Fine-tuning.** Rejection fine-tuning on the model's own successful runs, in the cloud
  ([docs/fine-tuning.md](docs/fine-tuning.md)). First check that a low-rank change survives 2-bit quantization.
- **Tool calls.** Count malformed and failed tool calls per agent, and compare Splash's parser with a lenient one
  such as [mote](https://github.com/ddalcu/mote)'s.
- **Faster decoding.** Unsloth's new MTP heads made llama.cpp about 1.5 times faster on a B200 GPU; Splash decodes
  with its own DFlash2 draft.
- **Upstream.** The two tuned constants as Splash options
  ([incoai/splash#1033](https://github.com/incoai/splash/issues/1033)), so the faster engine needs no rebuild.
- **Other Macs.** Other chips and 24 GB machines: see [CONTRIBUTING.md](CONTRIBUTING.md).
- **Speed with apps open.** Over 50 tok/s and much faster prompt reading while Claude and an agent app stay open:
  diagnosis, levers and measurements in [docs/speed-plan.md](docs/speed-plan.md).

</details>

## Twice as fast as llama.cpp, with more memory free

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/engines-dark.png">
  <img alt="llama.cpp against Splash on the same files: writing at 64K 25.2 vs 48.0 tok/s, at 128K 16.8 vs 44.2, reading an 8,000-token prompt 176 vs 439 tok/s, lowest free RAM 7 vs 26 %." src="docs/charts/engines-light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/first-token-dark.png">
  <img alt="Time to the first token of a new agent session: llama.cpp 5 min 17 s on a 36,579-token prompt, Splash 38 s on a 16,000-token prompt without cache, 0.1 s with its prompt cache." src="docs/charts/first-token-light.png">
</picture>

Both engines pass the same 16 of 18 checked tasks. Protocol, every setting tried and what was rejected:
[docs/results.md](docs/results.md).

## What makes it fast

- **Splash** ([incoai/splash](https://github.com/incoai/splash)) keeps in memory only the experts in use and reads
  the rest from the SSD. Routing is concentrated: 96 % of the experts a token needs are already in memory. A small
  DFlash2 draft proposes tokens that the model checks in one pass, 2.6 to 3.9 accepted per cycle.
- **A tuned engine** (`install/splash-build.sh`): two memory constants in Splash's source leave room for more
  experts, 61 % in memory instead of 50 %.
- **A 10.5 GB memory cap**: a little slower than no cap, and the Mac stays usable.
- **The persistent prompt cache**: an agent's long system prompt is read once, not at every session.
- **The internal SSD**: from an external USB disk, Splash runs at half the speed.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/tuned-engine-dark.png">
  <img alt="Writing speed per run: Splash from Homebrew 47.4, 48.1, 48.3 tok/s (mean 47.9); rebuilt engine 52.1, 52.6, 52.6, 54.9 (mean 53.0); rebuilt and capped at Homebrew's budget 48.6, 49.1." src="docs/charts/tuned-engine-light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/memory-cap-dark.png">
  <img alt="Memory cap: 10 GB gives 46.6 tok/s and 26 % RAM free; 10.5 GB (default) 48.7 and 23 %; 11.1 GB 47.6 and 19 %; no cap 53 to 54 and 12 %." src="docs/charts/memory-cap-light.png">
</picture>

## The models

`./qwen4 install` and `./qwen4 model` offer SC117's abliterated Qwen4-35B-A3B in four quants. Every file is pinned to
the Hugging Face revision that was measured and checked by SHA-256.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/quants-dark.png">
  <img alt="Writing speed against KLD per quant: UD-IQ2_XXS 53.0 tok/s, KLD 0.194, 14 of 18 tasks; UD-IQ2_XS 45, 0.162, 13; UD-Q2_K_XL 33.6, 0.093, 13; UD-Q3_K_XL 25.8, 0.057, 14." src="docs/charts/quants-light.png">
</picture>

| Quant | Writing | Download | |
|---|---|---|---|
| UD-IQ2_XXS | 54 tok/s | 36 GB | The fastest. Assembled on your Mac from Unsloth's file and SC117's 78 edited tensors, then checked against the measured file |
| UD-IQ2_XS | 44-47 tok/s | 24.5 GB | One download, nothing to assemble |
| UD-Q2_K_XL | 33-34 tok/s | 28 GB | |
| UD-Q3_K_XL | 25-26 tok/s | 31 GB | |

Closer quants cost speed and bought nothing on our tasks: all four solve 13 to 14 of 18 hard code and security
tasks, and the 3-bit one makes the same agent mistakes. Downloads include the 11.5 GB n-gram table every quant
shares, stored once.

## Using it

```bash
./qwen4 serve                  # q stops it; MAX_MEMORY=10G, CTX=65536, EFFORT=xhigh change the defaults
./qwen4 model                  # the quants and which one is served; ./qwen4 model UD-IQ2_XS switches
./qwen4 clients                # which agents are set up; ./qwen4 clients add opencode pi dsh desktop
./qwen4 pi                     # pi on the local model, with the agent method
./qwen4 dsh                    # DeepSeek Harness in the browser, on the local model
```

The server speaks the OpenAI and Anthropic APIs as `qwen4-35b-a3b`, so other agents can use it too. Each time it
starts, `qwen4 serve` updates the context size in the agents you set up.

**Memory.** Loading a model this size can freeze a 16 GB Mac. `qwen4 serve` refuses to start when memory is already
busy, runs one model at a time, and a watchdog (`serve/memguard.sh`) stops the engine if the Mac stops answering.

## As an agent

Measured as a coding, security and math agent on suites a program checks ([docs/agent.md](docs/agent.md)). Without a
system message it does not call its tools; with the method in [clients/method.md](clients/method.md) it runs its code
instead of handing it in unrun. The mistakes that remain, such as re-implementing a library instead of using it to
test, survive every prompt, quant and harness tried: they come from training, and
[docs/fine-tuning.md](docs/fine-tuning.md) is the plan.

<details>
<summary>Files</summary>

| | |
|---|---|
| `qwen4` | The command |
| `install/` | Installer, model files and the transplant, tuned engine |
| `serve/` | Server, live view, memory watchdog, a fake engine to test them (`serve/try-fake.sh`) |
| `ui/` | The look of the full-screen views: colors, status pills, bars, sparklines, big digits (curses) |
| `clients/` | Agent settings (OpenCode, pi, DeepSeek Harness and Desktop) and the agent method |
| `research/` | The bench: speed configurations, checked task suites, process metrics, weight analysis |
| `docs/` | Results, agent findings, fine-tuning plan, and the charts (`docs/charts/charts.py`) |

</details>

Measurements from other Macs are welcome: [CONTRIBUTING.md](CONTRIBUTING.md). MIT license; the model, Splash and the
agents have their own.
