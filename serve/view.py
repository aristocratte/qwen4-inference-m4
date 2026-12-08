"""What the Splash server started by `qwen4 serve` is doing: a full-screen view in a terminal, plain lines otherwise.

    python3 -I view.py --pid PID --log LOG --samples SAMPLES [--port 8091] [--title TEXT]

It reads Splash's log as it grows (loading, requests, memory waits), Splash's /status (the request in progress) and
the samples memguard.sh writes (free RAM, pressure, swap). It returns when the engine exits (0), when q is pressed
(10: the caller stops the server) or on Ctrl-C (130). UI=lines: one line an event and, in a terminal, one status line.
"""
from __future__ import annotations

import argparse
import curses
import dataclasses
import json
import locale
import os
import re
import subprocess
import sys
import time
import urllib.request
from typing import Dict, List, Optional

QUIT = 10
TIME = re.compile(r"(\d\d:\d\d:\d\d) (.*)")
WAITED = 5   # seconds a memory claim may wait before it is worth a warning (restoring the weights takes ~1 s)
RUNNING, DONE, CANCELLED = "running", "done", "cancelled"
CLIENTS = "OpenCode: opencode · pi: qwen4 pi · DeepSeek Harness: qwen4 dsh"


def group(n) -> str:
    return f"{int(n):,}"


def num(text: str) -> int:
    match = re.search(r"\d[\d,]*", text or "")
    return int(match.group().replace(",", "")) if match else 0


def first(pattern: str, text: str, default: float = 0.0) -> float:
    match = re.search(pattern, text)
    return float(match.group(1)) if match else default


@dataclasses.dataclass
class Request:
    id: str
    at: str
    prompt: int = 0
    cached: int = 0
    effort: str = ""
    output: Optional[int] = None
    read: Optional[int] = None      # tok/s reading the prompt, when it was long enough to say
    write: Optional[float] = None   # tok/s writing
    wait: Optional[float] = None    # seconds to the first token
    state: str = RUNNING


@dataclasses.dataclass
class Event:
    at: str
    text: str
    tone: str = ""                  # "", ok, warn, error
    request: bool = False           # a request starting or ending: the full screen shows those in its table


class Meter:
    """Tokens per second of one counter: since its first sample, or over the last `window` seconds."""

    def __init__(self, window: float = 0.0):
        self.window, self.key, self.samples = window, None, []

    def add(self, key, count: int, now: float) -> Optional[int]:
        if key != self.key:
            self.key, self.samples = key, []
        self.samples.append((now, count))
        while self.window and len(self.samples) > 2 and now - self.samples[1][0] >= self.window:
            self.samples.pop(0)
        then, before = self.samples[0]
        return int((count - before) / (now - then)) if len(self.samples) > 1 and now > then else None


class Memory:
    """Free RAM (%), pressure level (1 normal, 2 high, 4 critical) and swap (MB): memguard's last sample, or measured
    here every few seconds when there is none (GUARD=off)."""

    def __init__(self, samples: str):
        self.samples, self.measured, self.last = samples, 0.0, (100, 1, 0)

    def now(self):
        try:
            with open(self.samples, "rb") as file:
                file.seek(max(0, os.fstat(file.fileno()).st_size - 256))
                line = file.read().strip().split(b"\n")[-1].decode()
            at, level, free, swap = line.split("\t")[:4]
            if time.time() - int(at) < 5:
                return int(free), int(level), int(swap)
        except (OSError, ValueError, IndexError):
            pass
        if time.time() - self.measured >= 3:
            self.measured = time.time()
            swap = re.search(r"used = ([\d.]+)([MG])", run("sysctl", "-n", "vm.swapusage"))
            self.last = (int(first(r"free percentage: (\d+)", run("memory_pressure"), 100)),
                         int(first(r"(\d+)", run("sysctl", "-n", "kern.memorystatus_vm_pressure_level"), 1)),
                         int(float(swap.group(1)) * (1024 if swap.group(2) == "G" else 1)) if swap else 0)
        return self.last


def run(*command) -> str:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=3).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


class Watch:
    """The server as its log, /status and memguard's samples describe it."""

    def __init__(self, args):
        self.args = args
        self.memory = Memory(args.samples)
        self.offset, self.rest = 0, b""
        self.requests: Dict[str, Request] = {}
        self.events: List[Event] = []
        self.started, self.ready_at, self.checked, self.status_at = time.time(), None, 0.0, 0.0
        self.loading = ""
        self.read: Optional[int] = None      # the last speeds measured, tok/s
        self.write: Optional[float] = None
        self.live = ""                       # the speed being measured right now: read or write
        self.doing = ""                      # the request in progress, in words
        self.progress: Optional[float] = None   # share of the prompt read, while reading one
        self.asleep = False                  # Splash released the weights after 30 min without a request
        self.pending: Optional[float] = None
        self.warned = False
        self.reader, self.writer = Meter(), Meter(3)

    def event(self, at, text, tone="", request=False):
        self.events.append(Event(at, text, tone, request))

    def current(self) -> Optional[Request]:
        return next((r for r in reversed(list(self.requests.values())) if r.state == RUNNING), None)

    def poll_log(self):
        try:
            with open(self.args.log, "rb") as log:
                log.seek(self.offset)
                data = log.read()
        except OSError:
            return
        self.offset += len(data)
        *lines, self.rest = (self.rest + data).split(b"\n")
        for line in lines:
            text = line.decode("utf-8", "replace").rstrip("\r")
            match = TIME.fullmatch(text)
            at, text = match.groups() if match else (time.strftime("%H:%M:%S"), text)
            self.line(at, text)

    def line(self, at: str, line: str):
        parts = line.split(" · ")
        head = parts[0]

        def field(prefix):
            return next((p[len(prefix):] for p in parts[1:] if p.startswith(prefix)), "")

        r = None
        if head in ("Started", "Done", "Cancelled") and len(parts) > 1:
            rid = parts[1][len("request "):] if parts[1].startswith("request ") else parts[1]
            r = self.requests.setdefault(rid, Request(rid, at))
            r.prompt, r.cached = num(field("input ")) or r.prompt, num(field("cached ")) or r.cached
        if r and head == "Started":
            effort = field("effort ").split(" ")[-1]
            r.effort = "default" if effort in ("", "absent") else effort
            self.event(at, f"request {r.id}: {group(r.prompt)} tokens, {group(r.cached)} cached · reasoning {r.effort}",
                       request=True)
        elif r and head == "Done":
            r.output, r.wait = num(field("output ")), first(r"([\d.]+)", field("TTFT "))
            speed = next((p for p in parts if p.endswith(" tok/s")), None)
            r.write = float(speed.split()[0]) if speed else None
            fresh = r.prompt - r.cached
            r.read = int(fresh / r.wait) if fresh >= 512 and r.wait > 0 else None   # a short prompt says nothing
            r.state = DONE
            self.read, self.write = r.read or self.read, r.write or self.write
            speeds = (f" · reading {group(r.read)} tok/s" if r.read else "") + \
                     (f" · writing {r.write:.1f} tok/s" if r.write else "")
            self.event(at, f"request {r.id} done: {group(r.output)} tokens{speeds} · first token after {r.wait:.1f} s",
                       request=True)
        elif r and head == "Cancelled":
            r.output, r.state = num(field("output ")), CANCELLED
            self.event(at, f"request {r.id} cancelled by the client after {group(r.output)} tokens", "warn", True)
        elif head == "Error" and "streams/lookup" not in line:
            self.event(at, "error: " + line.split(" · ", 1)[-1], "error")
        elif head.startswith("Memory:"):
            if ": pending" in line:
                self.pending = self.pending or time.time()
            elif re.search(r"\bmet\b|cleared|growth available", line):
                self.pending, self.warned = None, False
        elif head.startswith("Weights released"):
            self.asleep = True
            minutes = int(first(r"after (\d+)", line)) // 60
            self.event(at, f"weights released after {minutes} min without a request")
        elif head == "Ready":
            self.event(at, "model ready", "ok")
        elif head.startswith("Loading"):
            self.loading = "reading the model"
        elif head.startswith("Weights loaded"):
            self.loading = "weights loaded"
        elif head.startswith("Warming up") and len(parts) > 1:
            step = re.match(r"(\d+) of (\d+)", parts[1])
            self.loading = f"warming up {step.group(1)} of {step.group(2)}" if step else "warming up"

    def fetch(self, path: str):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.args.port}{path}", timeout=1) as answer:
                return answer.status, answer.read()
        except (OSError, ValueError):
            return None, b""

    def splash_status(self, now: float):
        code, body = self.fetch("/status")
        try:
            status = json.loads(body) if code == 200 else {}
        except ValueError:
            status = {}
        self.asleep = bool((status.get("weights") or {}).get("released")) or (self.asleep and not status)
        active = (status.get("active_requests") or [None])[0]
        self.doing, self.progress, self.live = "", None, ""
        if not active:
            return
        rid, phase = active.get("id"), active.get("phase")
        if phase == "prefill":
            total, done = active.get("prompt_tokens") or 0, active.get("prompt_processed") or 0
            rate = self.reader.add(f"{rid}-read", done, now)
            self.read, self.live = rate or self.read, "read"
            self.progress = done / total if total else 0
            left = f" · {int((total - done) / rate)} s left" if rate else ""
            self.doing = f"request {rid} · prompt {group(done)} / {group(total)}{left}"
        elif phase == "decode":
            generated = active.get("generated_tokens") or 0
            rate = self.writer.add(f"{rid}-write", generated, now)
            self.write, self.live = rate or self.write, "write"
            self.doing = f"request {rid} · answer {group(generated)} tokens"
        elif phase == "waiting_resources":
            self.doing = f"request {rid} · waiting for memory"
        else:
            self.doing = f"request {rid} · " + {"queued": "queued"}.get(phase, str(phase))

    def refresh(self):
        now = time.time()
        self.poll_log()
        if self.pending and now - self.pending > WAITED and not self.warned:
            self.warned = True
            self.event(time.strftime("%H:%M:%S"), "Splash is waiting for memory: close some apps, "
                                                  "or restart with MAX_MEMORY=9G", "warn")
        if self.ready_at is None and now - self.checked >= 1:
            self.checked = now
            if self.fetch("/ready")[0] == 200:   # /health answers before the weights are loaded
                self.ready_at = now
        busy = self.current() is not None
        if not busy:   # the log said the request ended: /status is read only every 5 s from now on
            self.doing, self.progress, self.live = "", None, ""
        if self.ready_at and now - self.status_at >= (1 if busy else 5):
            self.status_at = now
            self.splash_status(now)

    def alive(self) -> bool:
        try:
            os.kill(self.args.pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        state = run("ps", "-o", "stat=", "-p", str(self.args.pid)).strip()
        return bool(state) and not state.startswith("Z")   # bash reaps the engine only after this returns


def level_word(level: int) -> str:
    return {1: "normal", 2: "high"}.get(level, "critical")


def swap_text(mb: int) -> str:
    return f"{mb / 1024:.1f} GB" if mb >= 1024 else f"{mb} MB"


# --- full screen ---------------------------------------------------------------------------------

COLUMNS = (("Time", 8), ("Request", 7), ("Prompt", 8), ("Cached", 8), ("Answer", 8), ("Read/s", 8),
           ("Write/s", 8), ("1st token", 9))


def table_row(r: Request):
    def maybe(value, show):
        return show(value) if value is not None else "…" if r.state == RUNNING else "–"

    write = "cancelled" if r.state == CANCELLED else maybe(r.write, lambda w: f"{w:.1f}")
    return (r.at, r.id, group(r.prompt) if r.prompt else "–", group(r.cached) if r.prompt else "–",
            maybe(r.output, group), maybe(r.read, group), write, maybe(r.wait, lambda s: f"{s:.1f} s"))


def line_of(values) -> str:
    return "  ".join(f"{v:<{w}}" if i == 0 else f"{v:>{w}}" for i, ((_, w), v) in enumerate(zip(COLUMNS, values)))


def full_screen(screen, watch: Watch) -> int:
    try:
        curses.curs_set(0)
        curses.use_default_colors()
        for pair, color in ((1, curses.COLOR_GREEN), (2, curses.COLOR_YELLOW), (3, curses.COLOR_RED)):
            curses.init_pair(pair, color, -1)
        green, yellow, red = (curses.color_pair(i) for i in (1, 2, 3))
    except curses.error:   # a terminal without colors
        green = yellow = red = curses.A_BOLD
    tones = {"ok": green, "warn": yellow, "error": red, "": 0}
    bold, dim = curses.A_BOLD, curses.A_DIM
    screen.timeout(250)
    ticked = 0.0
    while True:
        now = time.time()
        if now - ticked >= 1:
            ticked = now
            watch.refresh()
            if not watch.alive():
                return 0
        if screen.getch() in (ord("q"), ord("Q")):
            return QUIT

        rows, cols = screen.getmaxyx()
        screen.erase()

        def put(y, *segments):
            x = 0
            for text, attr in segments:
                if y >= rows or x >= cols - 1:
                    return
                text = text[: cols - 1 - x]
                try:
                    screen.addstr(y, x, text, attr)
                except curses.error:
                    return
                x += len(text)

        put(0, ("Qwen4", bold), ("  " + watch.args.title, dim))
        if watch.ready_at is None:
            put(1, ("Loading", yellow | bold), (f"  {int(now - watch.started)} s", 0),
                (f"  {watch.loading}" if watch.loading else "", dim))
        else:
            put(1, ("Ready", green | bold), (f"  http://127.0.0.1:{watch.args.port}", 0),
                ("  weights asleep, reloaded by the next request" if watch.asleep else "", dim))
        put(3, ("Writing   ", dim), (f"{watch.write:.1f} tok/s" if watch.write else "–",
                                     bold if watch.live == "write" else 0))
        put(4, ("Reading   ", dim), (f"{group(watch.read)} tok/s" if watch.read else "–",
                                     bold if watch.live == "read" else 0))
        free, level, swap = watch.memory.now()
        put(5, ("Memory    ", dim), (f"{free} % free", yellow if free < 15 else 0),
            (f"   pressure {level_word(level)}", dim if level == 1 else (yellow if level == 2 else red) | bold),
            (f"   swap {swap_text(swap)}", dim))
        if watch.doing:
            put(7, (watch.doing, bold))
            if watch.progress is not None:
                width = max(10, min(cols - 2, 60))
                done = int(width * min(max(watch.progress, 0), 1))
                put(8, ("█" * done, green), ("░" * (width - done), dim))
        elif watch.ready_at:
            put(7, ("no request", dim))

        notes = [e for e in watch.events if not e.request][-4:]
        bottom = rows - 2 - (len(notes) + 1 if notes else 0)   # the key line, then the latest notes above it
        requests = list(watch.requests.values())[::-1]
        if requests:
            put(10, (line_of([name for name, _ in COLUMNS]), dim))
            for y, r in zip(range(11, bottom), requests):
                put(y, (line_of(table_row(r)), bold if r.state == RUNNING else 0))
        elif watch.ready_at:
            put(10, (CLIENTS, dim))
        for y, e in zip(range(bottom + 1, rows - 1), notes):
            put(y, (e.at + "  ", dim), (e.text, tones[e.tone]))
        put(rows - 1, ("q", bold), ("  stop the server", dim))
        screen.refresh()


# --- plain lines ---------------------------------------------------------------------------------

def lines(watch: Watch, terminal: bool) -> int:
    clear = "\r\033[K" if terminal else ""
    bold, dimmed, end = ("\033[1m", "\033[2m", "\033[0m") if terminal else ("", "", "")
    colors = {"ok": "\033[32m", "warn": "\033[33m", "error": "\033[31m"} if terminal else {}
    shown, announced = 0, False
    while watch.alive():
        watch.refresh()
        for e in watch.events[shown:]:
            color = colors.get(e.tone, "")
            print(f"{clear}{color}{e.at}  {e.text}{end if color else ''}", flush=True)
        shown = len(watch.events)
        if watch.ready_at and not announced:
            announced = True
            print(f"{clear}Ready in {int(watch.ready_at - watch.started)} s: http://127.0.0.1:{watch.args.port}"
                  f"{dimmed} (Ctrl-C stops it){end}\n  {dimmed}{CLIENTS}{end}", flush=True)
        if terminal:
            free, level, swap = watch.memory.now()
            memory = f"{free} % RAM free" + ("" if level == 1 else f" · pressure {level_word(level)}")
            if watch.ready_at is None:
                text = f"{int(time.time() - watch.started)} s · {watch.loading or 'loading'}"
            else:
                read = f"reading {group(watch.read)} tok/s" if watch.read else "reading –"
                write = f"writing {watch.write:.1f} tok/s" if watch.write else "writing –"
                read = bold + read + end if watch.live == "read" else read
                write = bold + write + end if watch.live == "write" else write
                text = f"{watch.doing or dimmed + 'idle' + end} · {read} · {write}"
            print(f"{clear}  {text} · {memory}", end="", flush=True)
        time.sleep(1)
    print(clear, end="", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pid", type=int, required=True, help="the engine's process")
    parser.add_argument("--log", required=True)
    parser.add_argument("--samples", required=True, help="memguard.sh's samples")
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--title", default="")
    watch = Watch(parser.parse_args())
    terminal = sys.stdout.isatty() and os.environ.get("TERM", "dumb") != "dumb"
    try:
        if terminal and os.environ.get("UI", "") != "lines":
            locale.setlocale(locale.LC_ALL, "")
            if locale.getpreferredencoding(False).upper().replace("-", "") != "UTF8":   # the bar needs UTF-8
                locale.setlocale(locale.LC_ALL, "en_US.UTF-8")
            return curses.wrapper(full_screen, watch)
        return lines(watch, terminal)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
