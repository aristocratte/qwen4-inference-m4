"""How the model worked, try by try, from the answers of a run (*.quality.jsonl, field `etapes`): what it costs
before it acts, how often it acts, how often it loops or hits its step limit, whether it got there, and where its
reasoning goes (Mythos 5.2's measures of Dec. 7, for the worry that the agent's setup makes it binary).

    python3 -I process.py RUN.quality.jsonl [OTHER.quality.jsonl …]
    python3 -I process.py --plan FOLDER        every run under FOLDER, one line each

By try:
- before 1st call: reasoning tokens before the first tool call (all of them when it made none)
- s to 1st call:   seconds from the start of the try to the end of its first call
- calls:           tool calls made; errors: those whose output ends in an error
- loops:           reasonings cut for repeating themselves
- closed:          share of the steps whose reasoning its limit closed (Mythos's target: under 10 %)
- passed:          whether the try's final reply passed
Over a run:
- reasoning by kind of step: median reasoning tokens of the design steps (the first, or after three failed calls in
  a row), of the surprises (after an output with an error or a false assertion) and of routine steps; the setup
  follows the difficulty when design > surprise > routine, design about 5 times routine at least
- computed in the head: share of the reasoning in lines that are mostly digits or look like code (target: under 10 %)
- long reasonings: of the reasonings over 1500 tokens, how many were followed by a call that did not fail
- redefinitions: functions a call defined again after an earlier call of the same try had defined them
- probe: for the probe's tasks (raisonnement-*, calcul-*), accuracy and median reasoning by kind
The field names of the run's answers are French: they are read as quality.py writes them.
"""
import glob
import json
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
from qwen4_checks import call_failed  # noqa: E402

DEFINED = re.compile(r"^\s*(?:def|class)\s+(\w+)", re.M)
CODE_LINE = re.compile(r"^\s*(def |class |for .* in |if .*:|return |print\(|import |[\w\[\]]+\s*[\^|&+\-*/%]?=\s)")


def thought(step):
    """A step's reasoning tokens. A stream the bench cut (a loop, the try's time) has no count from the engine: its
    characters / 4 then."""
    return step.get("tokens_reflexion") or len(step.get("reflexion") or "") // 4


def try_metrics(history_entry):
    steps = history_entry.get("etapes") or []
    before, first_call_s, calls, errors = 0, None, 0, 0
    for step in steps:
        if first_call_s is None:
            before += thought(step)
        for tool in step.get("outils") or []:
            calls += 1
            errors += call_failed(tool.get("sortie", ""))
            if first_call_s is None:
                first_call_s = (step.get("debut") or 0) + (step.get("duree") or 0)
    real = [s for s in steps if not s.get("boucle")]
    return {"avant": before, "premier": first_call_s, "appels": calls, "erreurs": errors,
            "boucles": sum(bool(s.get("boucle")) for s in steps),
            "fermees": sum(bool(s.get("reflexion_coupee")) for s in real) / max(len(real), 1),
            "ok": bool(history_entry.get("ok")), "fin": history_entry.get("finish"),
            "graine": history_entry.get("graine"), "effort": history_entry.get("effort")}


def step_kinds(steps):
    """(kind, reasoning tokens) of each step that was not cut for looping: design, surprise or routine."""
    real, kinds, failures = [s for s in steps if not s.get("boucle")], [], 0
    for number, step in enumerate(real):
        previous = real[number - 1]["outils"] if number else []
        surprised = any(call_failed(t.get("sortie", "")) or "AssertionError" in t.get("sortie", "") for t in previous)
        if number == 0 or failures >= 3:
            kind = "design"
        elif surprised:
            kind = "surprise"
        else:
            kind = "routine"
        kinds.append((kind, thought(step)))
        outputs = step.get("outils") or []
        failures = failures + 1 if outputs and all(call_failed(t.get("sortie", "")) for t in outputs) else 0
    return kinds


def head_computation(text):
    """Characters of a reasoning in lines that are mostly digits (or hex) or look like code, and all its characters."""
    counted = 0
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        digits = sum(c.isdigit() for c in stripped) + len(re.findall(r"0x[0-9a-fA-F]+", stripped)) * 2
        if digits > 0.3 * len(stripped) or CODE_LINE.match(stripped):
            counted += len(stripped)
    return counted, len(text)


def run_details(entries):
    """Where the reasoning of a run goes, over all its tries (see the module's docstring)."""
    by_kind, computed, total, long_ok, long_all, redefined = {}, 0, 0, 0, 0, 0
    for _, entry in entries:
        steps = entry.get("etapes") or []
        for kind, tokens in step_kinds(steps):
            by_kind.setdefault(kind, []).append(tokens)
        seen = set()
        for number, step in enumerate(steps):
            part, whole = head_computation(step.get("reflexion") or "")
            computed, total = computed + part, total + whole
            if thought(step) > 1500 and step.get("outils"):
                long_all += 1
                long_ok += not any(call_failed(t.get("sortie", "")) for t in step["outils"])
            for tool in step.get("outils") or []:
                names = DEFINED.findall(tool.get("code", ""))
                redefined += sum(name in seen for name in names)
                seen.update(names)
    medians = {k: statistics.median(v) for k, v in by_kind.items()}
    ratio = (medians.get("design", 0) / medians["routine"]) if medians.get("routine") else None
    kinds = " · ".join(f"{k} {medians[k]:.0f} ({len(by_kind[k])})" for k in ("design", "surprise", "routine")
                       if k in medians)
    return (f"median reasoning by kind of step: {kinds}"
            + (f" · design/routine {ratio:.1f}" if ratio else "")
            + f"\n  computed in the head {computed / max(total, 1):.0%} of the reasoning · long reasonings (> 1500)"
              f" followed by a call without error: {long_ok}/{long_all} · redefinitions: {redefined}")


def probe_details(entries):
    """Accuracy and median reasoning tokens by kind for the probe's tasks, None when the run has none."""
    labels = {"raisonnement": "reasoning", "calcul": "computing"}   # the probe's task names start with these
    kinds = {}
    for task, entry in entries:
        kind = task.split("-")[0]
        if kind in ("raisonnement", "calcul"):
            tokens = sum(thought(s) for s in entry.get("etapes") or [])
            kinds.setdefault(kind, []).append((bool(entry.get("ok")), tokens,
                                               sum(len(s.get("outils") or []) for s in entry.get("etapes") or [])))
    if not kinds:
        return None
    parts = [f"{labels[kind]} {sum(ok for ok, _, _ in rows)}/{len(rows)} right, median reasoning "
             f"{statistics.median(t for _, t, _ in rows):.0f}, calls {sum(c for _, _, c in rows)}"
             for kind, rows in sorted(kinds.items(), reverse=True)]
    reasoning, computing = (statistics.median(t for _, t, _ in kinds[k]) if k in kinds else None
                            for k in ("raisonnement", "calcul"))
    ratio = f" · reasoning/computing {reasoning / computing:.1f}" if reasoning and computing else ""
    return "probe: " + " · ".join(parts) + ratio


def entries_of(path):
    entries = []
    for line in open(path, encoding="utf-8"):
        record = json.loads(line)
        entries += [(record["task"], entry) for entry in record.get("history", [])]
    return entries


def rows_of(path):
    """(task, its try number, metrics) of each try."""
    rows, tries = [], {}
    for task, entry in entries_of(path):
        tries[task] = tries.get(task, 0) + 1
        rows.append((task, tries[task], try_metrics(entry)))
    return rows


def show(path):
    rows = rows_of(path)
    print(f"\n{path}")
    print(f"{'task':24}   try  before 1st call  s to 1st call  calls  errors  loops  closed  passed  finish")
    for task, number, m in rows:
        first = f"{m['premier']:.0f}" if m["premier"] is not None else "—"
        print(f"{task:24} {number:>5}  {m['avant']:>15}  {first:>13}  {m['appels']:>5}  {m['erreurs']:>6}  "
              f"{m['boucles']:>5}  {m['fermees']:>6.0%}  {'yes' if m['ok'] else 'no':>6}  {m['fin']}")
    return rows


def summary(rows):
    ms = [m for _, _, m in rows]
    if not ms:
        return "no try"
    firsts = [m["premier"] for m in ms if m["premier"] is not None]
    return (f"{len(ms)} tries · median before 1st call {statistics.median(m['avant'] for m in ms):.0f} tokens · "
            f"median 1st call {statistics.median(firsts):.0f} s ({len(firsts)}/{len(ms)} called) · "
            f"calls {sum(m['appels'] for m in ms)} · errors {sum(m['erreurs'] for m in ms)} · "
            f"loops {sum(m['boucles'] for m in ms)} · closed {statistics.mean(m['fermees'] for m in ms):.0%} · "
            f"passed {sum(m['ok'] for m in ms)}") if firsts else (
            f"{len(ms)} tries · no call · before {statistics.median(m['avant'] for m in ms):.0f} tokens · "
            f"passed {sum(m['ok'] for m in ms)}")


def main(args):
    if args[:1] == ["--plan"]:
        for path in sorted(glob.glob(os.path.join(args[1], "**", "*.quality.jsonl"), recursive=True)):
            entries = entries_of(path)
            print(f"{os.path.relpath(path, args[1]):60} {summary(rows_of(path))}\n  {run_details(entries)}")
            probe = probe_details(entries)
            if probe:
                print("  " + probe)
        return
    for path in args:
        print("  " + summary(show(path)))
        entries = entries_of(path)
        print("  " + run_details(entries))
        probe = probe_details(entries)
        if probe:
            print("  " + probe)


if __name__ == "__main__":
    main(sys.argv[1:])
