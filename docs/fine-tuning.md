# Fine-tuning plan

Not run yet. The plan is rejection fine-tuning: train the model on its own successful agent runs, with LoRA on the full bf16 weights in the cloud, merge, requantize to 2 bits with an importance matrix, and measure on this Mac. Before spending on data, a one-hour test checks that a low-rank delta survives 2-bit quantization at all. Estimated total: 50 to 200 $.

## What it should fix

The agent's rhythm is in place (see [agent.md](agent.md)). What remains are strategy errors that neither prompt text, nor the harness guard, nor a worked example removed:

- applying a ban from the task ("without a cryptography module") to its own tests, and re-implementing AES instead of writing the attack, in every setting;
- handing in code it never ran, or explaining instead of acting;
- verifying against its own reconstruction when that reconstruction is wrong;
- suspecting the standard library rather than its own code;
- forgetting edge cases (empty input, one element).

The first one shows up with the 3-bit quant too, so it is not 2-bit damage. As of 7 Dec, no code or security fine-tune of this model was found at 2 bits.

## Method

1. Generate trajectories overnight on the Mac. The bench plays many tasks with several seeds and keeps the successful tries. The math suite draws new instances without end (`MATHS_GRAINE`); the code and security suites are smaller and need widening. `research/trajectories.py OUT.jsonl DIR…` extracts the successful tries in the agent's exact format: system message, task, each step's reasoning and tool call, the tool's real output, and the final answer. On 7 Dec this gave 69 trajectories over 34 tasks; several nights would give a few hundred.
2. Sort. Keep the successful tries and, for each task, the shortest (`meta.rang`, the try's rank by number of steps). Add corrected tries for the errors above, for example a padding-oracle run that tests its attack with `Crypto`. These corrected tries also come from the model itself: reruns with the guard, method sentences or worked examples, keeping only what succeeds. No outputs from a third-party model whose terms forbid this use.
3. Train in the cloud. LoRA on the full weights of the abliterated model in bf16 (about 70 GB), then merge, and requantize to IQ2_XXS with an importance matrix computed on code, math and security text.
4. Measure on the Mac, on tasks never seen in training and on the same cells as the 7 Dec runs, with `CONFIG=defaut+verify-all` so that tries are reproducible.

Trajectories in the agent's exact format, filtered by success with the shortest kept, are what can teach durably when to think.

## The risk to test first

At about 2.1 bits per weight, quantization noise may erase a low-rank LoRA delta. Before generating much data:

1. fine-tune for about an hour on the trajectories already collected;
2. merge, then quantize to IQ2_XXS;
3. measure whether the signature of the AES detour (the share of calls that build AES) still drops after quantization.

## Cost and hardware

| Step | Hardware | Cost |
|---|---|---|
| One-hour test | one H100 80 GB, or two A100 80 GB | 5 to 15 $, transfers included |
| Full training, 3 to 6 h | same | 20 to 60 $ |
| Whole plan (estimate) | | 50 to 200 $ |

- GPU rental runs about 2 to 4 $ an hour.
- The full weights, about 70 GB, are downloaded from Hugging Face onto the cloud machine, not onto the Mac.
- The Mac does the trajectory generation (free, overnight) and the final measurement. It does no training: a LoRA on this model does not fit in 16 GB. At 4 bits the 35B model weighs about 20 GB, MLX does not stream experts from the SSD, and Splash does not load LoRA adapters.

## Open decisions

- A GPU provider, for example RunPod.
- A budget cap for the one-hour test, then for the full run.
- The nights of trajectory generation on the Mac.
