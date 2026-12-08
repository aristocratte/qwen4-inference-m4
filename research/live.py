"""Live view of the benchmark that is running. Ctrl-C to quit; the benchmark goes on.

    python3 -I live.py                  what the model writes, as it writes it: each task's prompt, its reasoning, its
                                        answer, and what running it showed
    python3 -I live.py --table          the tasks done, the one in progress, memory
    python3 -I live.py --table FOLDER   the same for the run whose files are in FOLDER

Both follow the latest run under $QWEN4_MODELS/bench and move to the next one when it starts. They only read: the
run's live log (*.live.txt, written by quality.py), its answers (*.quality.jsonl), the bench's memory samples
(*.mem.tsv) and Splash's /status.
"""
import glob
import json
import os
import shutil
import sys
import time
import urllib.request

BENCH = os.path.join(os.environ.get("QWEN4_MODELS", os.path.expanduser("~/models")), "bench")
PORT = os.environ.get("PORT", "8092")
SUITES = {"codecyber": "qwen4_codecyber", "offensif": "qwen4_offensif", "web": "qwen4_web"}
PRESSURE = {1: "normal", 2: "warning", 4: "critical"}
GREEN, RED, YELLOW, DIM, BOLD, RESET = "\033[32m", "\033[31m", "\033[33m", "\033[2m", "\033[1m", "\033[0m"


def latest_run():
    """The folder and configuration of the run that started last."""
    starts = glob.glob(os.path.join(BENCH, "**", "*.t0"), recursive=True)
    if not starts:
        return None, None
    t0 = max(starts, key=os.path.getmtime)
    return os.path.dirname(t0), os.path.basename(t0)[:-3]


def task_names(folder):
    """The suite's task names in order, when the folder says which suite it ran."""
    name = next((s for s in SUITES if s in folder), None)
    if not name:
        return []
    sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
    try:
        return [task[0] for task in __import__(SUITES[name]).TASKS]
    except Exception:
        return []


def read_jsonl(path):
    try:
        with open(path) as f:
            return [json.loads(line) for line in f if line.strip()]
    except (OSError, ValueError):
        return []


def last_line(path):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 400))
            return f.read().decode(errors="replace").strip().splitlines()[-1].split("\t")
    except (OSError, IndexError):
        return None


def engine():
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/status", timeout=1) as r:
            return json.load(r)
    except (OSError, ValueError):
        return None


def duration(seconds):
    seconds = int(seconds)
    return f"{seconds // 3600} h {seconds % 3600 // 60:02d}" if seconds >= 3600 else f"{seconds // 60} min {seconds % 60:02d}"


def number(n):
    return f"{n:,}"


def screen(folder, config, names):
    done = read_jsonl(os.path.join(folder, config + ".quality.jsonl"))
    status = engine()
    finished = os.path.exists(os.path.join(folder, "quality.tsv")) and status is None
    suite = os.path.basename(folder)
    passed = sum(r["ok"] for r in done)
    total = len(names) or len(done)
    try:
        started = float(open(os.path.join(folder, config + ".t0")).read().split()[0])
    except (OSError, ValueError, IndexError):
        started = time.time()
    lines = [f"{BOLD}Qwen4 · {suite}{RESET}   {passed} passed of {len(done)} done · {total} tasks   "
             f"{DIM}{duration(time.time() - started)}{RESET}", ""]

    active = (status or {}).get("active_requests") or []
    if finished:
        lines.append(f"{BOLD}finished{RESET}")
    elif active:
        request = active[0]
        tries = sum(r.get("tries", 1) for r in done)
        attempt = max(1, (status.get("requests", {}).get("submitted", tries + 1)) - tries)
        current = names[len(done)] if len(done) < len(names) else "next task"
        age = request.get("age_ms", 0) / 1000
        tokens = request.get("generated_tokens", 0)
        speed = tokens / age if age > 1 else 0
        lines.append(f"{YELLOW}▶{RESET} {BOLD}{current}{RESET}   try {attempt}   {number(tokens)} tokens"
                     f"   {speed:.0f} tok/s   {duration(age)}")
    else:
        lines.append(f"{DIM}loading the model, or grading…{RESET}")

    sample = last_line(os.path.join(folder, config + ".mem.tsv"))
    if sample and len(sample) >= 4:
        level = int(sample[1]) if sample[1].isdigit() else 1
        color = GREEN if level == 1 else YELLOW if level == 2 else RED
        lines.append(f"  free RAM {sample[2]} %   pressure {color}{PRESSURE.get(level, sample[1])}{RESET}"
                     f"   swap {number(int(float(sample[3])))} MB")
    lines.append("")

    by_name = {r["task"]: r for r in done}
    for name in names or [r["task"] for r in done]:
        r = by_name.get(name)
        if r is None:
            mark = f"{YELLOW}▶{RESET}" if active and name == (names[len(done)] if len(done) < len(names) else None) else f"{DIM}·{RESET}"
            lines.append(f"{mark} {DIM}{name}{RESET}")
            continue
        history = r.get("history", [])
        used = [((h.get("usage") or {}).get("completion_tokens") or 0) for h in history]
        tries = len(history) or r.get("tries", 1)
        mark = f"{GREEN}✓{RESET}" if r["ok"] else f"{RED}✗{RESET}"
        detail = f"{tries} {'tries' if tries > 1 else 'try'}   " + " · ".join(number(u) for u in used) + " tokens"
        lines.append(f"{mark} {name:<26} {DIM}{detail}{RESET}")
    return lines


def latest_live():
    logs = glob.glob(os.path.join(BENCH, "**", "*.live.txt"), recursive=True)
    return max(logs, key=lambda p: os.stat(p).st_birthtime) if logs else None


def follow():
    """Prints the newest live log as it grows, from its last 6000 characters; moves to a newer one when it appears."""
    current, handle = None, None
    try:
        while True:
            newest = latest_live()
            if newest and newest != current:
                current, handle = newest, open(newest, encoding="utf-8", errors="replace")
                handle.seek(0, 2)
                handle.seek(max(0, handle.tell() - 6000))
                handle.readline()
                sys.stdout.write(f"\n{BOLD}══ {os.path.relpath(newest, BENCH)} ══{RESET}\n")
            text = handle.read() if handle else ""
            if text:
                sys.stdout.write(text)
                sys.stdout.flush()
            else:
                if not handle:
                    sys.stdout.write("\rWaiting for a run that writes a live log…")
                    sys.stdout.flush()
                time.sleep(0.2)
    except KeyboardInterrupt:
        sys.stdout.write(RESET + "\n")


def main():
    if "--table" not in sys.argv:
        follow()
        return
    args = [a for a in sys.argv[1:] if a != "--table"]
    folder, config = (args[0], None) if args else latest_run()
    if folder and not config:
        config = next((os.path.basename(p)[:-3] for p in glob.glob(os.path.join(folder, "*.t0"))), "defaut")
    if not folder:
        print(f"No run found under {BENCH}.")
        return
    names = task_names(folder)
    sys.stdout.write("\033[?1049h\033[?25l")
    try:
        while True:
            if not args:
                newest, newest_config = latest_run()
                if newest != folder:
                    folder, config, names = newest, newest_config, task_names(newest)
            width = shutil.get_terminal_size().columns
            text = "\n".join(line[:width + 20] for line in screen(folder, config, names))
            sys.stdout.write("\033[H\033[2J" + text + "\n")
            sys.stdout.flush()
            time.sleep(2)
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write("\033[?25h\033[?1049l")


if __name__ == "__main__":
    main()
