"""qwen4 install: checks this Mac, then installs Splash, the DFlash2 draft, a quant of Qwen4-35B-A3B, optionally the
tuned engine, and sets up the agents you pick. Full screen in a terminal.

    qwen4 install                       the interactive installer
    qwen4 install --dry-run             the same screens, nothing downloaded or written
    qwen4 install --yes [--model UD-IQ2_XXS] [--tuned] [--clients opencode,pi,dsh,desktop]   no questions

Nothing here loads the model: Splash's own check reads the files' headers and digests only.
"""
from __future__ import annotations

import argparse
import curses
import dataclasses
import locale
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable, List, Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "clients"))
sys.path.insert(0, str(HERE.parent / "ui"))
import clients  # noqa: E402
import models  # noqa: E402
import tui  # noqa: E402

MIN_MACOS = 26   # Splash's releases are built for macOS 26 and later


# --- what this Mac has ----------------------------------------------------------------------------

@dataclasses.dataclass
class Check:
    label: str
    value: str
    state: str      # ok, warn, fail
    fix: str = ""


def sh(*command) -> str:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def splash_version() -> str:
    return sh("brew", "list", "--versions", "splash").replace("splash", "").strip() if shutil.which("brew") else ""


def has_metal() -> bool:
    return bool(sh("xcrun", "-f", "metal"))


def machine_checks() -> List[Check]:
    chip = sh("sysctl", "-n", "machdep.cpu.brand_string") or platform.machine()
    ram = int(sh("sysctl", "-n", "hw.memsize") or 0) // 2**30
    macos = platform.mac_ver()[0] or "?"
    major = int(macos.split(".")[0]) if macos[:1].isdigit() else 0
    free = models.free_bytes()
    splash = splash_version()
    return [
        Check("Chip", chip, "ok" if platform.machine() == "arm64" else "fail", "Splash needs Apple Silicon"),
        Check("Memory", f"{ram} GB", "ok" if ram >= 16 else "fail", "this model needs 16 GB"),
        Check("macOS", macos, "ok" if major >= MIN_MACOS else "fail", f"Splash needs macOS {MIN_MACOS} or later"),
        Check("Homebrew", "installed" if shutil.which("brew") else "missing",
              "ok" if shutil.which("brew") else "fail", "install it from https://brew.sh"),
        Check("Splash", splash or "will be installed", "ok"),
        Check("Xcode", "Metal compiler found" if has_metal() else "not found: the tuned engine is off",
              "ok" if has_metal() else "warn"),
        Check("Disk", f"{models.gb(free)} free in {models.DATA}", "ok" if free > 20e9 else "warn",
              "the smallest quant needs about 25 GB"),
    ]


# --- what to do -----------------------------------------------------------------------------------

@dataclasses.dataclass
class Choices:
    quant: models.Quant
    tuned: bool
    clients: List[str]


@dataclasses.dataclass
class Step:
    title: str
    action: Callable
    state: str = "pending"   # pending, running, done, failed
    note: str = ""


def plan(choices: Choices) -> List[Step]:
    steps = []
    if not splash_version():
        steps.append(Step("Install Splash (Homebrew, about 120 MB)",
                          lambda report: models.run(["brew", "install", "incoai/tap/splash"], report)))
    if not all((models.DRAFT / r.path).is_file() for r in models.DRAFT_FILES):
        steps.append(Step("Download the DFlash2 draft (790 MB)", models.ensure_draft))
    q = choices.quant
    if not q.installed():
        how = "assemble" if q.assembled else "download"
        steps.append(Step(f"Install {q.name} ({how}, {models.gb(models.download_bytes(q))} to download)",
                          lambda report: models.install(q, report)))
    steps.append(Step(f"Check {q.name} with Splash", lambda report: models.splash_check(q, report)))
    steps.append(Step(f"Serve {q.name}", lambda report: models.set_active(q)))
    if choices.tuned:
        steps.append(Step("Build the tuned Splash engine (+9 % writing)",
                          lambda report: models.run(["bash", str(HERE / "splash-build.sh")], report)))
    for key in choices.clients:
        steps.append(Step(f"Set up {clients.CLIENTS[key][0]}", lambda report, key=key: clients.add([key])))
    return steps


class Runner:
    """Runs the steps in a thread; the screen reads its state."""

    def __init__(self, steps: List[Step], dry_run: bool):
        self.steps, self.dry_run = steps, dry_run
        self.progress = None     # (done, total, rate) of the step running
        self.log: List[str] = []
        self.finished = False
        self.lock = threading.Lock()

    def report(self, kind, **data):
        with self.lock:
            if kind == "progress":
                self.progress = (data["done"], data["total"], data.get("rate"))
            elif kind == "step":
                self.log.append(data["text"])
                self.progress = None
            elif kind == "log":
                self.log.append("  " + data["line"])
            del self.log[:-200]

    def start(self):
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        for step in self.steps:
            step.state = "running"
            self.progress = None
            try:
                if self.dry_run:
                    for i in range(20):
                        self.report("progress", done=i + 1, total=20, rate=None)
                        time.sleep(0.05)
                else:
                    step.action(self.report)
                step.state = "done"
            except (models.InstallError, OSError, SystemExit) as error:
                step.state, step.note = "failed", str(error)
                break
        self.finished = True


# --- full screen ----------------------------------------------------------------------------------

class Screen:
    """The installer's pages, in the look `qwen4 serve` uses (ui/tui.py)."""

    def __init__(self, stdscr):
        self.s = stdscr
        try:
            curses.curs_set(0)
        except curses.error:
            pass
        self.theme = tui.Theme()
        self.green, self.yellow, self.red = self.theme["ok"], self.theme["warn"], self.theme["error"]
        self.accent, self.bold, self.dim = self.theme["accent"], curses.A_BOLD, self.theme["dim"]
        self.y = 0

    def start(self, title: str, step: str = ""):
        self.s.erase()
        x = tui.pill(self.s, 0, 2, "Qwen4", self.theme, "accent")
        tui.put(self.s, 0, x + 2, [("installer", self.dim)])
        tui.put(self.s, 2, 2, [(title, curses.A_BOLD)])
        if step:
            _, cols = self.s.getmaxyx()
            tui.put(self.s, 0, max(2, cols - len(step) - 3), [(step, self.dim)])
        self.y = 4

    def put(self, *segments, y: Optional[int] = None):
        tui.put(self.s, self.y if y is None else y, 2, segments)
        if y is None:
            self.y += 1

    def keys(self, hint: str):
        """The key line: each key in bold, what it does dimmed ("enter continue   q quit")."""
        rows, _ = self.s.getmaxyx()
        segments = []
        for part in hint.split("   "):
            key, _, what = part.partition(" ")
            segments += [(key, curses.A_BOLD), (f" {what}   ", self.dim)]
        tui.put(self.s, rows - 1, 2, segments)
        self.s.refresh()

    def mark(self, state: str):
        return {"ok": ("✓ ", self.green), "warn": ("! ", self.yellow), "fail": ("✗ ", self.red),
                "done": ("✓ ", self.green), "failed": ("✗ ", self.red), "running": ("› ", self.bold),
                "pending": ("· ", self.dim)}[state]


def machine_screen(ui: Screen, checks: List[Check]) -> bool:
    blocked = [c for c in checks if c.state == "fail"]
    while True:
        ui.start("This Mac", "1 of 4")
        for c in checks:
            ui.put(ui.mark(c.state), (f"{c.label:10}", ui.dim), (c.value, 0),
                   (f"  {c.fix}" if c.state != "ok" and c.fix else "", ui.dim))
        ui.y += 1
        if blocked:
            ui.put(("This Mac cannot run the model as set up here.", ui.red))
            ui.keys("q quit")
        else:
            ui.keys("enter continue   q quit")
        key = ui.s.getch()
        if key == ord("q"):
            return False
        if key in (10, 13) and not blocked:
            return True


def model_screen(ui: Screen) -> Optional[models.Quant]:
    current = models.active()
    index = models.QUANTS.index(current) if current else 0
    while True:
        ui.start("Choose the model", "2 of 4")
        ui.put((f"  {'Quant':12}{'Writing':14}{'KLD':>6}  {'Download':>9}  {'Disk peak':>9}", ui.dim))
        free = models.free_bytes()
        for i, q in enumerate(models.QUANTS):
            need = models.needed_bytes(q)
            fits = free - need >= models.KEEP_FREE
            state = "served" if q is current else "installed" if q.installed() else \
                "from archive" if q.archived() else "" if fits else "not enough disk"
            line = (f"{q.name:12}{q.writing:14}{q.kld:6.3f}  {models.gb(models.download_bytes(q)):>9}  "
                    f"{models.gb(need):>9}  {state}")
            pointer = "› " if i == index else "  "
            ui.put((pointer, ui.bold), (line, ui.bold if i == index else (0 if fits else ui.dim)))
        ui.y += 1
        notes = {
            "UD-IQ2_XXS": "Fastest. Assembled here from Unsloth's file and SC117's abliterated tensors, "
                          "then checked against the measured file.",
            "UD-IQ2_XS": "One download, nothing to assemble. Same quality on our tasks.",
            "UD-Q2_K_XL": "Closer to the full model (KLD), slower. No better on our tasks.",
            "UD-Q3_K_XL": "Closest to the full model, half the speed. No better on our tasks.",
        }
        ui.put((notes[models.QUANTS[index].name], ui.dim))
        ui.keys("↑ ↓ choose   enter continue   b back   q quit")
        key = ui.s.getch()
        if key == curses.KEY_UP:
            index = (index - 1) % len(models.QUANTS)
        elif key == curses.KEY_DOWN:
            index = (index + 1) % len(models.QUANTS)
        elif key in (ord("b"), curses.KEY_LEFT):
            return None
        elif key == ord("q"):
            raise KeyboardInterrupt
        elif key in (10, 13):
            q = models.QUANTS[index]
            if q.installed() or models.free_bytes() - models.needed_bytes(q) >= models.KEEP_FREE:
                return q


def extras_screen(ui: Screen, metal: bool, client_rows) -> Optional[tuple]:
    items = [("tuned", "Tuned Splash engine", "+9 % writing, needs Xcode, a few minutes to build", metal, metal)]
    for key, label, installed, configured in client_rows:
        note = "already set up" if configured else "" if installed else "not installed"
        items.append((key, label, note, installed and not configured, installed and not configured))
    chosen = {key: default for key, _, _, default, _ in items}
    index = 0
    while True:
        ui.start("Engine and agents", "3 of 4")
        for i, (key, label, note, _, enabled) in enumerate(items):
            box = "[x]" if chosen[key] else "[ ]"
            attr = (ui.bold if i == index else 0) if enabled else ui.dim
            ui.put(("› " if i == index else "  ", ui.bold), (f"{box} {label:22}", attr), (note, ui.dim))
            if i == 0:
                ui.y += 1
                ui.put(("  Agents to set up for Qwen4", ui.dim))
        ui.keys("↑ ↓ move   space toggle   enter continue   b back   q quit")
        key = ui.s.getch()
        if key == curses.KEY_UP:
            index = (index - 1) % len(items)
        elif key == curses.KEY_DOWN:
            index = (index + 1) % len(items)
        elif key == ord(" ") and items[index][4]:
            chosen[items[index][0]] = not chosen[items[index][0]]
        elif key in (ord("b"), curses.KEY_LEFT):
            return None
        elif key == ord("q"):
            raise KeyboardInterrupt
        elif key in (10, 13):
            return chosen["tuned"], [k for k, *_ in items[1:] if chosen[k]]


def review_screen(ui: Screen, steps: List[Step], dry_run: bool) -> bool:
    while True:
        ui.start("Ready to install" + (" (dry run: nothing is changed)" if dry_run else ""), "4 of 4")
        for step in steps:
            ui.put(("· ", ui.dim), (step.title, 0))
        ui.y += 1
        ui.put((f"Files go to {models.DATA}. Downloads resume if the network drops; run again to continue.", ui.dim))
        ui.keys("enter install   b back   q quit")
        key = ui.s.getch()
        if key in (10, 13):
            return True
        if key in (ord("b"), curses.KEY_LEFT):
            return False
        if key == ord("q"):
            raise KeyboardInterrupt


def progress_screen(ui: Screen, runner: Runner):
    ui.s.timeout(200)
    runner.start()
    while True:
        ui.start("Installing" + (" (dry run)" if runner.dry_run else ""))
        for step in runner.steps:
            ui.put(ui.mark(step.state), (step.title, ui.bold if step.state == "running" else 0))
            if step.note:
                ui.put(("  " + step.note, ui.red))
        ui.y += 1
        with runner.lock:
            progress, log = runner.progress, list(runner.log)
        if progress and not runner.finished:
            done, total, rate = progress
            width = max(10, min(ui.s.getmaxyx()[1] - 30, 60))
            filled, empty = tui.bar(done / total if total else 0, width)
            speed = f"  {rate / 1e6:.0f} MB/s" if rate else ""
            ui.put((filled, ui.accent), (empty, ui.theme["track"]),
                   (f"  {done / total:5.1%}{speed}" if total else "", ui.dim))
        ui.y += 1
        rows, _ = ui.s.getmaxyx()
        for line in log[-max(0, rows - ui.y - 2):]:
            ui.put((line, ui.dim))
        if runner.finished:
            failed = any(s.state == "failed" for s in runner.steps)
            ui.keys("enter " + ("quit" if failed else "continue"))
            ui.s.timeout(-1)
            while ui.s.getch() not in (10, 13, ord("q")):
                pass
            return
        ui.keys("installing… q leaves (a download resumes next time)")
        if ui.s.getch() == ord("q"):
            raise KeyboardInterrupt


def done_screen(ui: Screen, choices: Choices, steps: List[Step], dry_run: bool):
    failed = next((s for s in steps if s.state == "failed"), None)
    ui.start(("Stopped" if failed else "Done") + (" (dry run: nothing was changed)" if dry_run else ""))
    if failed:
        ui.put(("✗ ", ui.red), (failed.title, 0))
        ui.put(("  " + failed.note, ui.dim))
        ui.y += 1
        ui.put(("Fix it and run qwen4 install again: finished steps are skipped.", 0))
    else:
        ui.put(("✓ ", ui.green), (f"{choices.quant.name} is installed and served by qwen4 serve", 0))
        ui.y += 1
        ui.put(("Start the server", ui.dim))
        ui.put(("  qwen4 serve", ui.bold))
        if choices.clients:
            ui.y += 1
            ui.put(("Then", ui.dim))
            for key in choices.clients:
                ui.put((f"  {clients.CLIENTS[key][0]:18}", 0), (clients.HOW[key], ui.bold))
    ui.keys("enter quit")
    ui.s.timeout(-1)
    while ui.s.getch() not in (10, 13, ord("q")):
        pass


def interactive(stdscr, dry_run: bool) -> int:
    ui = Screen(stdscr)
    ui.s.keypad(True)
    if not machine_screen(ui, machine_checks()):
        return 1
    stage, quant, extras = "model", None, None
    while True:
        if stage == "model":
            quant = model_screen(ui)
            if quant is None:
                if not machine_screen(ui, machine_checks()):
                    return 1
                continue
            stage = "extras"
        elif stage == "extras":
            extras = extras_screen(ui, has_metal(), clients.status())
            stage = "model" if extras is None else "review"
        else:
            choices = Choices(quant, extras[0], extras[1])
            steps = plan(choices)
            if not review_screen(ui, steps, dry_run):
                stage = "extras"
                continue
            progress_screen(ui, Runner(steps, dry_run))
            done_screen(ui, choices, steps, dry_run)
            return 0 if all(s.state == "done" for s in steps) else 1


# --- without questions ----------------------------------------------------------------------------

def unattended(args) -> int:
    for c in machine_checks():
        print(f"{c.label:10} {c.value}{'  ✗ ' + c.fix if c.state == 'fail' else ''}")
        if c.state == "fail":
            return 1
    names = [n for n in (args.clients or "").split(",") if n]
    unknown = [n for n in names if n not in clients.CLIENTS]
    if args.model not in models.BY_NAME or unknown:
        print(f"Unknown: {args.model if args.model not in models.BY_NAME else ', '.join(unknown)}")
        return 2
    quant = models.BY_NAME[args.model]
    if not quant.installed() and models.free_bytes() - models.needed_bytes(quant) < models.KEEP_FREE:
        print(f"✗ Not enough disk for {quant.name}: {models.gb(models.free_bytes())} free, it needs "
              f"{models.gb(models.needed_bytes(quant))} and {models.gb(models.KEEP_FREE)} must stay free")
        return 1
    steps = plan(Choices(quant, args.tuned and has_metal(), names))
    for step in steps:
        print(f"› {step.title}", flush=True)
        if args.dry_run:
            continue
        try:
            step.action(models.printer)
        except (models.InstallError, OSError, SystemExit) as error:
            print(f"✗ {error}")
            return 1
    print("✓ Dry run: nothing was changed." if args.dry_run else "✓ Done. Start the server: qwen4 serve")
    return 0


def main(argv: List[str]) -> int:
    parser = argparse.ArgumentParser(prog="qwen4 install", description=__doc__.split("\n")[0])
    parser.add_argument("--yes", action="store_true", help="no questions: install what the other options say")
    parser.add_argument("--model", default="UD-IQ2_XXS", help=", ".join(models.BY_NAME))
    parser.add_argument("--tuned", action="store_true", help="build the tuned Splash engine (needs Xcode)")
    parser.add_argument("--clients", default="", help="comma-separated: " + ",".join(clients.CLIENTS))
    parser.add_argument("--dry-run", action="store_true", help="show the steps, change nothing")
    args = parser.parse_args(argv)
    if args.yes or not sys.stdout.isatty():
        return unattended(args)
    locale.setlocale(locale.LC_ALL, "")
    if locale.getpreferredencoding(False).upper().replace("-", "") != "UTF8":
        locale.setlocale(locale.LC_ALL, "en_US.UTF-8")
    try:
        return curses.wrapper(interactive, args.dry_run)
    except KeyboardInterrupt:
        print("Stopped. Run qwen4 install again to continue: finished steps are skipped.")
        return 130
    finally:
        models.stop_children()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
