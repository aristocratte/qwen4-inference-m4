"""The bench's successful agent tries as training trajectories, in the agent's own format: the system message the try
had, the task, then each step's reasoning and tool call, the tool's real output, and the final reply (Mythos 5.2:
trajectories in the exact agent format, filtered by success, the shortest kept, teach when to think durably).

    python3 -I trajectories.py OUTPUT.jsonl FOLDER [FOLDER …]

One JSON line a try: {"messages": [...], "meta": {...}}, messages in the OpenAI chat format the bench sends to
Splash, reasoning in `reasoning_content`. Only the native harness's tries (pi's have no python session), only the
ones that passed. meta.rank is the try's rank by number of steps among its task's successes (1: the shortest).
The warm-up examples are left out: the point is behavior without them. A cell of the web tasks asked vaguely
(folder name starting with W-, or a try's suite web-vague) gets the vague prompt.
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import quality  # noqa: E402
import qwen4_codecyber  # noqa: E402
import qwen4_maths  # noqa: E402
import qwen4_offensif  # noqa: E402
import qwen4_sonde  # noqa: E402
import qwen4_web  # noqa: E402


def prompts(vague):
    found = {}
    for module in (qwen4_codecyber, qwen4_offensif, qwen4_web, qwen4_sonde, qwen4_maths):
        found.update({name: prompt for name, prompt, _, _ in module.TASKS})
    if vague:
        found.update({name: prompt for name, prompt, _, _ in qwen4_web.TASKS_VAGUE})
    return found


def trajectory(entry, task, prompt, system, tool):
    messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    for number, step in enumerate(entry["etapes"]):
        if step.get("boucle"):
            continue   # a looping reasoning was cut and never entered the history
        if not step["outils"]:
            messages.append({"role": "assistant", "content": step["reponse"], "reasoning_content": step["reflexion"]})
            continue
        calls = [{"id": f"appel_{number}_{i}", "type": "function",
                  "function": {"name": "python", "arguments": json.dumps({"code": t["code"]}, ensure_ascii=False)}}
                 for i, t in enumerate(step["outils"])]
        messages.append({"role": "assistant", "content": step["reponse"], "reasoning_content": step["reflexion"],
                         "tool_calls": calls})
        messages += [{"role": "tool", "tool_call_id": call["id"], "content": t["sortie"]}
                     for call, t in zip(calls, step["outils"])]
    return {"messages": messages, "tools": [tool], "meta": {"task": task}}


def main(output, folders):
    systems = {name: setup.system for name, setup in quality.SETUPS.items()}
    found = []
    for folder in folders:
        for path in sorted(glob.glob(os.path.join(folder, "**", "*.quality.jsonl"), recursive=True)):
            cell = os.path.basename(os.path.dirname(path))
            for line in open(path, encoding="utf-8"):
                record = json.loads(line)
                for entry in record["history"]:
                    if not entry.get("ok") or entry.get("harnais", "native") not in ("native", "natif") or not entry.get("etapes"):
                        continue
                    setup = entry.get("dispositif") or "v1"
                    vague = cell.startswith("W-") or entry.get("suite") == "web-vague"
                    prompt = prompts(vague).get(record["task"])
                    if prompt is None or setup not in systems:
                        continue
                    system = systems[setup]
                    if entry.get("tools_venv"):   # recorded since Dec. 8
                        system += "\n\n" + quality.LIBRARIES
                    if record["task"] in qwen4_web.WORKBENCHES:
                        system += "\n\n" + qwen4_web.WORKBENCH_NOTE
                    item = trajectory(entry, record["task"], prompt, system, quality.python_tool(setup != "v1"))
                    item["meta"].update(cell=cell, setup=setup, seed=entry.get("graine"),
                                        steps=sum(not s.get("boucle") for s in entry["etapes"]),
                                        calls=sum(len(s["outils"]) for s in entry["etapes"]))
                    found.append(item)
    by_task = {}
    for item in found:
        by_task.setdefault(item["meta"]["task"], []).append(item)
    for items in by_task.values():
        for rank, item in enumerate(sorted(items, key=lambda i: i["meta"]["steps"]), 1):
            item["meta"]["rank"] = rank
    with open(output, "w", encoding="utf-8") as out:
        for item in found:
            out.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"{len(found)} successful trajectories, {len(by_task)} tasks → {output}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
