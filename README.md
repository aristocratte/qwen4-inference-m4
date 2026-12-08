# Qwen4-35B-A3B on a 16 GB Mac

A 35B mixture-of-experts model running locally on a MacBook Pro M4 with 16 GB of RAM at about 50 tokens per second,
with a 128K context and room left for other apps. One command installs it, one serves it, and your coding agents
(OpenCode, pi, DeepSeek Harness) use it.

```bash
git clone https://github.com/aristocratte/qwen4-inference-m4
cd qwen4-inference-m4
./qwen4 install     # checks the Mac, installs Splash and the model, sets up your agents
./qwen4 serve       # the server on http://127.0.0.1:8091, with a live view
```

Needs an Apple Silicon Mac with 16 GB, macOS 26 or later, Homebrew, and 25 to 50 GB of free disk depending on the
model. Xcode is optional (it builds a faster engine).

## Results

MacBook Pro M4, 16 GB, model on the internal SSD, 128K context.

| | llama.cpp, tuned | Splash, tuned (this repo) |
|---|---|---|
| Writing | 25.2 tok/s at 64K, 16.8 at 128K | 48.7 tok/s with the 10.5 GB memory cap, 53 to 54 without |
| Reading a prompt | 176 tok/s | 396 to 443 tok/s |
| Lowest free RAM | 7 % | 23 % with the cap, macOS memory pressure never at warning |
| First token of a new agent session | 5 min 17 s | 0.1 s from the second session on |

![llama.cpp against Splash: writing at 64K 25.2 vs 48.0 tok/s, at 128K 16.8 vs 44.2, reading 176 vs 439 tok/s, lowest free RAM 7 vs 26 %](docs/charts/engines.svg)

![Time to the first token of a new agent session: llama.cpp 5 min 17 s, Splash 38 s without cache, 0.1 s with its prompt cache](docs/charts/first-token.svg)

Same score on the checked tasks with both engines. Details, protocol and everything that was tried and rejected:
[docs/results.md](docs/results.md).

## The models

`qwen4 install` and `qwen4 model` offer SC117's abliterated Qwen4-35B-A3B in four quants. Every file is pinned to the
Hugging Face revision that was measured and checked by SHA-256.

| Quant | Writing | KLD to the full model | Download | |
|---|---|---|---|---|
| UD-IQ2_XXS | 54 tok/s | 0.194 | 36 GB | Fastest. Assembled on your Mac from Unsloth's file and SC117's 78 edited tensors, then checked against the measured file |
| UD-IQ2_XS | 44-47 tok/s | 0.162 | 24.5 GB | One download, nothing to assemble |
| UD-Q2_K_XL | 33-34 tok/s | 0.093 | 28 GB | |
| UD-Q3_K_XL | 25-26 tok/s | 0.057 | 31 GB | |

![Writing speed against KLD per quant: UD-IQ2_XXS 53 tok/s, KLD 0.194; UD-IQ2_XS 45, 0.162; UD-Q2_K_XL 34, 0.093; UD-Q3_K_XL 26, 0.057](docs/charts/quants.svg)

No larger quant scored better on 18 hard code and security tasks (13 to 14 of 18 for all), and the 3-bit one made
the same agent mistakes. Downloads include the 11.5 GB n-gram table that every quant shares; it is stored once.

## What makes it fast

- **Splash** ([incoai/splash](https://github.com/incoai/splash)) keeps in memory only the experts in use and reads
  the rest from the SSD. Routing is concentrated: 96 % of the experts a token needs are already in memory. A small
  DFlash2 draft proposes tokens that the model checks in one pass, 2.6 to 3.9 accepted per cycle.
- **A tuned engine** (`install/splash-build.sh`, optional): two memory constants in Splash's source leave room for
  more experts, 61 % in memory instead of 50 %, and writing goes from 47.9 to 53.0 tok/s.
- **A 10.5 GB memory cap**: 10 % slower than no cap, and the Mac stays usable.
- **The persistent prompt cache**: an agent's long system prompt is read once, not at every session.
- **The internal SSD**: from an external USB disk, Splash runs at half the speed.

## Using it

```bash
./qwen4 serve                  # q stops it; MAX_MEMORY=10G, CTX=65536, EFFORT=xhigh to change the defaults
./qwen4 model                  # the quants and which one is served; ./qwen4 model UD-IQ2_XS to switch
./qwen4 clients                # which agents are set up; ./qwen4 clients add opencode pi dsh desktop
./qwen4 pi                     # pi on the local model, with the method below
./qwen4 dsh                    # DeepSeek Harness in the browser on the local model
```

The server speaks the OpenAI and Anthropic APIs as `qwen4-35b-a3b`, so other agents can use it too. `qwen4 serve`
updates the context size in the agents you set up each time it starts.

**Memory.** Loading a model this size can freeze a 16 GB Mac. `qwen4 serve` refuses to start when memory is already
busy, runs one model at a time, and a watchdog (`serve/memguard.sh`) stops the engine if the Mac stops answering.

## As an agent

The model was measured as a coding, security and math agent with suites a program checks
([docs/agent.md](docs/agent.md)). Without a system message it does not call its tools; with the method in
[clients/method.md](clients/method.md) it runs its code instead of handing it in unrun. The mistakes that remain
(re-implementing a library instead of using it to test, checking against its own wrong reconstruction) survive every
prompt, quant and harness tried: they come from training. [docs/fine-tuning.md](docs/fine-tuning.md) is the plan.

## Roadmap

- **Looped adapter on code and math.** `LOOP=3 ./qwen4 serve` runs the middle layers three times a token with
  [sliderforthewin's adapter](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B). Its author's controlled
  re-test found no overall gain, but 46 to 49 % shorter reasoning on tool use and code repair. Next: T=3 against the
  plain model on this repo's code and math suites, same memory cap for both.
- **GSQ-RCO IQ2_S.** SC117's abliteration on ISTA-DASLab's non-uniform quant, 1.3 GB larger than UD-IQ2_XXS (KLD
  0.069 by SC117's protocol, not comparable as is with Unsloth's figures). 31 to 33 tok/s measured so far, under
  memory pressure. Next: speed and quality with the Mac idle, then into `qwen4 model` if it holds.
- **Fine-tuning against the agent mistakes.** Rejection fine-tuning on the model's own successful runs, in the cloud
  ([docs/fine-tuning.md](docs/fine-tuning.md)). First check that a low-rank change survives 2-bit quantization.
- **Tool calls.** Count malformed and failed tool calls per agent (OpenCode, pi, DeepSeek Harness), and compare
  Splash's parser with a lenient one such as [mote](https://github.com/ddalcu/mote)'s.
- **Faster decoding.** Unsloth's new MTP heads made llama.cpp about 1.5 times faster on a B200 GPU; Splash decodes
  with its own DFlash2 draft. Follow Splash for MTP or a longer draft.
- **Upstream.** Make the two tuned constants options of Splash
  ([incoai/splash#1033](https://github.com/incoai/splash/issues/1033)), so the tuned engine needs no rebuild.
- **Other Macs.** Measurements on other chips and 24 GB machines: see [CONTRIBUTING.md](CONTRIBUTING.md).

## Files

| | |
|---|---|
| `qwen4` | The command |
| `install/` | Installer, model files and the transplant, tuned engine |
| `serve/` | Server, live view, memory watchdog, a fake engine to test them (`serve/try-fake.sh`) |
| `clients/` | Agent settings (OpenCode, pi, DeepSeek Harness and Desktop) and the method |
| `research/` | The bench: speed configurations, checked task suites, process metrics, weight analysis |
| `docs/` | Results, agent findings, fine-tuning plan |

## License

MIT for this repo. The model, Splash and the agents have their own licenses.
